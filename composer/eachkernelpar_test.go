package composer

import (
	"errors"
	"runtime"
	"slices"
	"strconv"
	"sync/atomic"
	"testing"
	"time"
)

func namedKernels(n int, serial bool) []*Kernel {
	ks := make([]*Kernel, n)
	for i := range ks {
		ks[i] = &Kernel{Name: strconv.Itoa(i), serial: serial}
	}
	return ks
}

// TestEachKernelParKeepsTheKernelsOrderAndTheFirstError holds the side by side
// walk to what a walk one at a time gives: results in the kernels' order, a
// kernel formed into several kept in place, and the error of the first
// kernel that failed, not of the one that failed first in time.
func TestEachKernelParKeepsTheKernelsOrderAndTheFirstError(t *testing.T) {
	errFirst, errLater := errors.New("first"), errors.New("later")
	f := func(k *Kernel) ([]*Kernel, bool, error) {
		switch k.Name {
		case "3":
			return nil, false, errFirst
		case "11":
			return nil, false, errLater
		case "5":
			return []*Kernel{{Name: "5a"}, {Name: "5b"}}, true, nil
		case "7":
			return nil, true, nil
		}
		return nil, false, nil
	}
	for _, serial := range []bool{false, true} {
		if _, err := eachKernelPar("t", namedKernels(16, serial), f); !errors.Is(err, errFirst) {
			t.Errorf("serial %v: error %v, want the first kernel's", serial, err)
		}
		got, err := eachKernelPar("t", namedKernels(16, serial), func(k *Kernel) ([]*Kernel, bool, error) {
			if k.Name == "3" || k.Name == "11" {
				return nil, false, nil
			}
			return f(k)
		})
		if err != nil {
			t.Fatal(err)
		}
		var names []string
		for _, k := range got {
			names = append(names, k.Name)
		}
		want := []string{"0", "1", "2", "3", "4", "5a", "5b", "6", "8", "9", "10", "11", "12", "13", "14", "15"}
		if !slices.Equal(names, want) {
			t.Fatalf("serial %v: kernels %v, want %v", serial, names, want)
		}
	}
}

// TestEachKernelParWalksSideBySide has each of two kernels wait to meet the
// other: a walk one at a time never lets them meet, and a serial one runs
// them in the kernels' order.
func TestEachKernelParWalksSideBySide(t *testing.T) {
	var ran atomic.Int64
	ks := namedKernels(2, false)
	for _, k := range ks {
		k.fanned = &ran
	}
	var arrived, met atomic.Int64
	_, err := eachKernelPar("t", ks, func(k *Kernel) ([]*Kernel, bool, error) {
		arrived.Add(1)
		for end := time.Now().Add(5 * time.Second); time.Now().Before(end); {
			if arrived.Load() == 2 {
				met.Add(1)
				break
			}
			runtime.Gosched()
		}
		return nil, false, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if met.Load() != 2 {
		t.Errorf("%d of 2 kernels met the other in flight: the walk ran them one at a time", met.Load())
	}
	if ran.Load() != 1 {
		t.Errorf("the walk counted %d passes side by side, want 1", ran.Load())
	}
	serial := namedKernels(2, true)
	var order []string
	if _, err := eachKernelPar("t", serial, func(k *Kernel) ([]*Kernel, bool, error) {
		order = append(order, k.Name)
		return nil, false, nil
	}); err != nil {
		t.Fatal(err)
	}
	if len(order) != 2 || order[0] != "0" || order[1] != "1" {
		t.Errorf("a serial walk ran kernels %v, want 0 then 1", order)
	}
}
