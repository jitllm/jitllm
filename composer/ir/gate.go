package ir

import (
	"fmt"
	"time"
)

// The page gate: a workgroup's wait on a word the HOST advances, through a
// copy on another stream, rather than another workgroup.
//
// OpGate (Args = gate, bell, armed; Imm = the bell's flag word, and the
// wait's bound in microseconds above GateBoundShift) is reached by every
// thread of the workgroup, with a workgroup barrier before it and after.
// Thread 0 reads the gate's word 0, then, past a fence at system scope that
// publishes every store the workgroup made before the gate to the host,
// stores armed (0 or 1) in the bell's flag word. Armed, it holds the
// workgroup until the gate's word moves off what it read, at most the bound:
// past it, it stores 1 in the bell's word after the flag (the fault word)
// and goes on. The bell is host memory the device maps; the host polls the
// flag, does its work, and moves the gate's word behind that work on a
// stream of its own, so the work has landed when the workgroup passes.
//
// The word it waits on is the host's: a kernel holding a gate stores nothing
// to the gate buffer (Validate). Nothing on the device advances it, so the
// wait needs no other workgroup resident -- a launch of one workgroup holds
// it -- and the copy engine that moves it is not a multiprocessor (the CUDA
// Programming Guide, "Asynchronous Concurrent Execution": a copy on one
// stream overlaps a kernel on another where the device has an async engine,
// CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT).
//
// The bound turns a host that never answers into a fault the host reads in
// the bell, never a launch that does not end.

// GateBoundShift is where OpGate's bound sits in its Imm.
const GateBoundShift = 32

// GateWords is the bell words a gate uses from its flag word: the flag and
// the fault.
const GateWords = 2

// Gate is OpGate: armed raises the bell's flag word flag and waits for the
// host to move gate's word 0, at most bound.
func (b *Builder) Gate(gate, bell, armed Value, flag int, bound time.Duration) {
	us := bound.Microseconds()
	b.emit(Op{Kind: OpGate, Type: Void, Args: [3]Value{gate, bell, armed}, Imm: int64(flag) | max(us, 1)<<GateBoundShift})
}

// GateBound is OpGate o's bound, and its flag word.
func GateBound(o Op) (time.Duration, int) {
	return time.Duration(o.Imm>>GateBoundShift) * time.Microsecond, int(o.Imm & (1<<GateBoundShift - 1))
}

// validateGates checks every gate: its gate and bell are u32 parameters, and
// nothing in the kernel stores to the gate.
func (k *Kernel) validateGates() error {
	gates := map[int]bool{}
	for i, o := range k.Ops {
		if o.Kind != OpGate {
			continue
		}
		for j, what := range [2]string{"gate", "bell"} {
			p := k.paramOf(o.Args[j])
			if p < 0 {
				return fmt.Errorf("ir: op %d: a page gate's %s must be a parameter", i, what)
			}
			if k.Params[p].Elem != U32 {
				return fmt.Errorf("ir: op %d: page gate %s %q is %s, not u32", i, what, k.Params[p].Name, k.Params[p].Elem)
			}
		}
		gates[k.paramOf(o.Args[0])] = true
	}
	for i, o := range k.Ops {
		if (o.Kind == OpStore || o.Kind == OpStoreV) && gates[k.paramOf(o.Args[0])] {
			return fmt.Errorf("ir: op %d stores to a page gate's word, which only the host moves", i)
		}
	}
	return nil
}
