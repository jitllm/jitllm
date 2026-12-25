package composer

import (
	"reflect"
	"slices"
	"testing"
	"unsafe"
)

// TestEveryKernelFieldIsInItsWords changes each field a kernel holds, at
// every depth, one at a time, and requires the kernel's words to change: a
// field the plan missed would hand a kernel another kernel's walk. The
// fields the plan skips change nothing.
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
				if top && (f.Name == "Passes" || f.Name == "vwords" || f.Name == "serial" || f.Name == "fanned") {
					if f.Name == "Passes" {
						old := k.Passes
						k.Passes = append(slices.Clone(old), "another")
						if !slices.Equal(words(), base) {
							t.Errorf("%s.%s is in the words", path, f.Name)
						}
						k.Passes = old
					}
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
