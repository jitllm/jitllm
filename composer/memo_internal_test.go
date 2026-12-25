package composer

import (
	"reflect"
	"slices"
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
	words := func() []uint64 { return m.plan.put(nil, unsafe.Pointer(k)) }
	base := words()
	leaves := 0
	var visit func(v reflect.Value, path string, top bool)
	visit = func(v reflect.Value, path string, top bool) {
		switch v.Kind() {
		case reflect.Struct:
			for i := range v.NumField() {
				f := v.Type().Field(i)
				fv := settable(v.Field(i))
				if top && (f.Name == "vwords" || f.Name == "serial" || f.Name == "fanned") {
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
				if top && (name == "vwords" || name == "serial" || name == "fanned") {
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
