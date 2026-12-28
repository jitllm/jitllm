package composer

import (
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"
	"unsafe"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// TestAWalkHeldForAnotherRequestIsTheWalk forms each request while the walks
// of another are held (formCache.memo), and requires its codes, the passes
// each recorded among them, to be those it forms alone: a kernel that walks
// a run another request's kernel walked becomes what walking it makes.
func TestAWalkHeldForAnotherRequestIsTheWalk(t *testing.T) {
	var reqs []Request
	for _, w := range []int{64, 128, 192} {
		for _, rows := range []int{1, 4} {
			req := keyRequest()
			req.Graph = graph.MatVec(jlm.RoleOutput, w, 256)
			req.Step.Rows = rows
			reqs = append(reqs, req)
		}
	}
	want := make([][]Code, len(reqs))
	for i, req := range reqs {
		_, codes, err := Default().Form(req)
		if err != nil {
			t.Fatal(err)
		}
		want[i] = codes
	}
	replayed := int64(0)
	for i := range reqs {
		for j := range reqs {
			if i == j {
				continue
			}
			r := Default()
			r.cache.enter()
			if _, _, err := r.Form(reqs[j]); err != nil {
				t.Fatal(err)
			}
			_, codes, err := r.Form(reqs[i])
			if err != nil {
				t.Fatal(err)
			}
			rp, _ := r.Replays()
			replayed += rp
			r.cache.leave()
			if !reflect.DeepEqual(codes, want[i]) {
				t.Errorf("request %d formed after request %d differs from it formed alone", i, j)
			}
		}
	}
	if replayed == 0 {
		t.Fatal("no walk was replayed: the gate saw no held walk")
	}
}

// TestAKernelAlikeButInItsNamesTakesItsWalk forms sampler draws whose
// kernels are alike but in the values they read and write, each while the
// walks of another are held, and requires its codes to be those a registry
// holding no walks forms, every kernel walking itself, with walks taken
// across names and values among them (formCache.stood): a stand-in's walk
// with its names and values put back is the kernel's own walk.
func TestAKernelAlikeButInItsNamesTakesItsWalk(t *testing.T) {
	var reqs []Request
	for _, c := range []graph.SampleCut{{}, {Prob: true}, {TopK: true}, {Typical: true}} {
		c.NVocab = 300
		reqs = append(reqs, Request{Graph: c.Build(), Formats: map[jlm.Role]jlm.Type{}, Step: Step{Rows: 1, Page: 64, Keys: 1},
			Device: cpuDevice(hostArm())})
	}
	// Matrix products of a step of rows on a card, whose split reductions
	// read the call's table: a pass finds it as the table's own operand
	// (Table.op), which no stand-in may rename.
	for _, role := range []jlm.Role{jlm.RoleOutput, jlm.RoleFFNUp} {
		req := keyRequest()
		req.Graph, req.Step.Rows = graph.MatVec(role, 64, 4096), 4
		req.Formats = map[jlm.Role]jlm.Type{role: jlm.TypeQ4}
		reqs = append(reqs, req)
	}
	want := make([][]Code, len(reqs))
	for i, req := range reqs {
		r := Default()
		r.cache = nil
		_, codes, err := r.Form(req)
		if err != nil {
			t.Fatal(err)
		}
		want[i] = codes
	}
	stood := int64(0)
	for i := range reqs {
		for j := range reqs {
			if i == j {
				continue
			}
			r := Default()
			r.cache.enter()
			if _, _, err := r.Form(reqs[j]); err != nil {
				t.Fatal(err)
			}
			_, codes, err := r.Form(reqs[i])
			if err != nil {
				t.Fatal(err)
			}
			stood += r.cache.stood.Load()
			r.cache.leave()
			if !reflect.DeepEqual(codes, want[i]) {
				t.Errorf("request %d formed after request %d differs from it formed with no walks held", i, j)
			}
		}
	}
	if stood == 0 {
		t.Fatal("no walk was taken across names or values: the gate saw no stand-in")
	}
	t.Logf("%d walks taken across names or values", stood)
}

// TestEveryOperandOfAKernelStandsIn fills a kernel with an operand, each of
// its own name, wherever its type holds one, and requires eachOperand to
// visit every one: the memo's key stands in each operand the kernel holds
// (wordOperand), and a stand-in reads in place only those eachOperand
// visits, so an operand it misses would key two kernels alike that walk
// apart.
func TestEveryOperandOfAKernelStandsIn(t *testing.T) {
	var k Kernel
	n := 0
	var fill func(v reflect.Value, depth int)
	fill = func(v reflect.Value, depth int) {
		if depth > 6 {
			return
		}
		if v.Type() == reflect.TypeFor[Operand]() {
			v.Addr().Interface().(*Operand).Name = "operand" + strconv.Itoa(n)
			n++
			return
		}
		switch v.Kind() {
		case reflect.Pointer:
			if v.IsNil() {
				v.Set(reflect.New(v.Type().Elem()))
			}
			fill(v.Elem(), depth+1)
		case reflect.Slice:
			if v.Len() == 0 {
				v.Set(reflect.MakeSlice(v.Type(), 1, 1))
			}
			for i := range v.Len() {
				fill(v.Index(i), depth+1)
			}
		case reflect.Array:
			for i := range v.Len() {
				fill(v.Index(i), depth+1)
			}
		case reflect.Struct:
			for i := range v.NumField() {
				if f := v.Field(i); f.CanSet() {
					fill(f, depth+1)
				} else {
					fill(reflect.NewAt(f.Type(), unsafe.Pointer(f.UnsafeAddr())).Elem(), depth+1)
				}
			}
		}
	}
	fill(reflect.ValueOf(&k).Elem(), 0)
	if n == 0 {
		t.Fatal("no operand was filled: the gate saw no field")
	}
	seen := map[string]bool{}
	k.eachOperand(func(o *Operand) { seen[o.Name] = true })
	for i := range n {
		if !seen["operand"+strconv.Itoa(i)] {
			t.Errorf("a kernel holds %d operands and eachOperand misses operand%d", n, i)
		}
	}
	t.Logf("%d operands, each visited", n)
}

// TestEveryKernelFieldIsInItsWords changes each field a kernel holds, at
// every depth, one at a time, its passes' record among them, and requires
// the kernel's words to change: a field the plan missed would hand a kernel
// another kernel's walk.
func TestEveryKernelFieldIsInItsWords(t *testing.T) {
	m, err := newWalkMemo()
	if err != nil {
		t.Fatal(err)
	}
	k := &Kernel{}
	kv := reflect.ValueOf(k).Elem()
	fill(kv, true)
	words := func() []uint64 { return m.plan.put(nil, unsafe.Pointer(k), nil) }
	base := words()
	leaves := 0
	var visit func(v reflect.Value, path string, top bool)
	visit = func(v reflect.Value, path string, top bool) {
		switch v.Kind() {
		case reflect.Struct:
			for i := range v.NumField() {
				f := v.Type().Field(i)
				fv := settable(v.Field(i))
				if top && (f.Name == "vwords" || f.Name == "serial" || f.Name == "fanned" || f.Name == "fan") {
					continue
				}
				visit(fv, path+"."+f.Name, false)
			}
		case reflect.Array:
			for i := range v.Len() {
				visit(v.Index(i), path+"[]", false)
			}
		case reflect.Slice:
			old := v.Interface()
			v.Set(reflect.MakeSlice(v.Type(), 0, 0))
			if slices.Equal(words(), base) {
				t.Errorf("%s: an empty slice has the words of a filled one", path)
			}
			v.Set(reflect.Zero(v.Type()))
			nilWords := words()
			v.Set(reflect.MakeSlice(v.Type(), 0, 0))
			if slices.Equal(words(), nilWords) {
				t.Errorf("%s: a nil slice has an empty one's words", path)
			}
			v.Set(reflect.ValueOf(old))
			visit(v.Index(0), path+"[0]", false)
		case reflect.Pointer:
			old := v.Interface()
			v.Set(reflect.Zero(v.Type()))
			if slices.Equal(words(), base) {
				t.Errorf("%s: a nil pointer has the words of a set one", path)
			}
			v.Set(reflect.ValueOf(old))
			visit(v.Elem(), path+"*", false)
		default:
			leaves++
			old := reflect.ValueOf(v.Interface())
			switch v.Kind() {
			case reflect.Bool:
				v.SetBool(!v.Bool())
			case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
				v.SetInt(v.Int() + 1)
			case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
				v.SetUint(v.Uint() + 1)
			case reflect.Float32, reflect.Float64:
				v.SetFloat(v.Float() + 1)
			case reflect.String:
				v.SetString(v.String() + "x")
			default:
				t.Fatalf("%s: a %s", path, v.Kind())
			}
			if slices.Equal(words(), base) {
				t.Errorf("%s is not in the words", path)
			}
			v.Set(old)
		}
		if !slices.Equal(words(), base) {
			t.Fatalf("%s: the kernel did not come back", path)
		}
	}
	visit(kv, "Kernel", true)
	if leaves < 200 {
		t.Fatalf("%d fields changed: the walk did not reach the kernel's", leaves)
	}
}

// TestAKernelComesBackFromItsBytes holds a kernel as the memo does, every
// field at every depth set, negative, wide, nil and empty among them, and
// requires the kernel read back to be the kernel: its words, and every field
// the bytes hold.
func TestAKernelComesBackFromItsBytes(t *testing.T) {
	m, err := newWalkMemo()
	if err != nil {
		t.Fatal(err)
	}
	defer m.drop()
	for _, shape := range []string{"filled", "negative", "empty"} {
		k := &Kernel{}
		kv := reflect.ValueOf(k).Elem()
		fill(kv, true)
		switch shape {
		case "negative":
			bend(kv)
		case "empty":
			k.Space, k.Loops = []int{}, nil
			k.Nodes[0].Ax, k.Pick = []int{}, nil
		}
		k.Passes = nil
		b := m.bytes.write(nil, unsafe.Pointer(k), &m.strs)
		c := new(Kernel)
		if rest := m.bytes.read(m.held.put(b), unsafe.Pointer(c), &m.strs); len(rest) != 0 {
			t.Fatalf("%s: %d bytes left over", shape, len(rest))
		}
		if !slices.Equal(m.plan.put(nil, unsafe.Pointer(c), nil), m.plan.put(nil, unsafe.Pointer(k), nil)) {
			t.Errorf("%s: the kernel read back has other words", shape)
		}
		if !reflect.DeepEqual(c, k) {
			t.Errorf("%s: the kernel read back differs", shape)
		}
		if shape == "empty" && (c.Space == nil || c.Loops != nil || c.Nodes[0].Ax == nil) {
			t.Errorf("an empty slice read back nil, or a nil one empty")
		}
	}
}

// bend makes every integer v reaches negative where it can be, the widest
// unsigned ones their top bit, and every float negative.
func bend(v reflect.Value) {
	switch v.Kind() {
	case reflect.Struct:
		for i := range v.NumField() {
			bend(settable(v.Field(i)))
		}
	case reflect.Array, reflect.Slice:
		for i := range v.Len() {
			bend(v.Index(i))
		}
	case reflect.Pointer:
		if !v.IsNil() {
			bend(v.Elem())
		}
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		v.SetInt(-v.Int() - 1<<(v.Type().Bits()-2))
	case reflect.Uint64, reflect.Uint, reflect.Uintptr:
		v.SetUint(v.Uint() | 1<<63)
	case reflect.Float32, reflect.Float64:
		v.SetFloat(-v.Float() - 0.5)
	}
}

// fill gives every slice v reaches one element and every pointer a value,
// each scalar a value of its own, the kernel's skipped fields aside.
func fill(v reflect.Value, top bool) {
	n := 0
	var at func(v reflect.Value, top bool)
	at = func(v reflect.Value, top bool) {
		switch v.Kind() {
		case reflect.Struct:
			for i := range v.NumField() {
				name := v.Type().Field(i).Name
				if top && (name == "vwords" || name == "serial" || name == "fanned" || name == "fan") {
					continue
				}
				at(settable(v.Field(i)), false)
			}
		case reflect.Array:
			for i := range v.Len() {
				at(v.Index(i), false)
			}
		case reflect.Slice:
			v.Set(reflect.MakeSlice(v.Type(), 1, 1))
			at(v.Index(0), false)
		case reflect.Pointer:
			v.Set(reflect.New(v.Type().Elem()))
			at(v.Elem(), false)
		case reflect.Bool:
			v.SetBool(n%2 == 0)
		case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
			v.SetInt(int64(n % 100))
		case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
			v.SetUint(uint64(n % 100))
		case reflect.Float32, reflect.Float64:
			v.SetFloat(float64(n))
		case reflect.String:
			v.SetString("s")
		}
		n++
	}
	at(v, top)
}

// settable is v made settable, an unexported field too.
func settable(v reflect.Value) reflect.Value {
	if v.CanSet() {
		return v
	}
	return reflect.NewAt(v.Type(), unsafe.Pointer(v.UnsafeAddr())).Elem()
}

// TestARefusalOfAStandInNamesItsKernel holds a refusal the memo replays for
// a kernel alike but in its names to name that kernel: a run's refusal of a
// stand-in is held as any walk is (walkMemo.keep), so its message is given
// back the names the stand-ins stood for, while it stays the refusal it was
// (a PressureError of register pressure, of the same parts), naming what its
// kernel was made of as the kernel the memo replays it for.
func TestARefusalOfAStandInNamesItsKernel(t *testing.T) {
	m, err := newWalkMemo()
	if err != nil {
		t.Fatal(err)
	}
	k := &Kernel{Name: "blk.7.ffn_up", Bufs: []Buf{{Operand: Operand{Kind: OperandWeight, Name: "blk.7.ffn_up.weight"}}}}
	s := m.standIns(k)
	c, _ := m.standIn(k, s, nil)
	made := []MadeAt{{3, c.Bufs[0].Operand}}
	refused := &PressureError{Made: [][]MadeAt{made}, Jammed: made, Err: fmt.Errorf("%s: the floats do not fit the vector registers: %w", c.Name, ErrRegisterPressure)}
	other := fmt.Errorf("%s reads %s past its end", c.Name, c.Bufs[0].Operand.Name)
	r := s.restore(walked{at: 2, errs: []error{refused, other}})
	var pe *PressureError
	if !errors.As(r.errs[0], &pe) || pe != r.errs[0] || !errors.Is(pe, ErrRegisterPressure) {
		t.Fatalf("the refusal replayed is no longer a refusal of register pressure: %v", r.errs[0])
	}
	want := []MadeAt{{3, k.Bufs[0].Operand}}
	if len(pe.Made) != 1 || !slices.Equal(pe.Made[0], want) || !slices.Equal(pe.Jammed, want) {
		t.Fatalf("the refusal replayed names %v (jammed %v), want the kernel's own %v", pe.Made, pe.Jammed, want)
	}
	if refused.Made[0][0] == want[0] {
		t.Fatal("the stand-in's refusal named the kernel's own operand: the gate renamed nothing")
	}
	for i, want := range []string{"blk.7.ffn_up: the floats", "blk.7.ffn_up reads blk.7.ffn_up.weight past"} {
		if got := r.errs[i].Error(); !strings.HasPrefix(got, want) || strings.IndexByte(got, 0) >= 0 {
			t.Errorf("refusal %d reads %q, want it to name the kernel (%q...)", i, got, want)
		}
	}
	if strings.IndexByte(refused.Error(), 0) < 0 {
		t.Fatal("the stand-in's refusal named no stand-in: the gate renamed nothing")
	}
}
