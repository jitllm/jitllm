package ptx

import "github.com/jitllm/jitllm/composer/ir"

// The page gate (ir/gate.go) against the PTX memory model (PTX ISA, "Memory
// Consistency Model"): the bar.sync before it orders the workgroup's stores
// before thread 0 at CTA scope, and thread 0's fence.sc.sys, cumulative,
// publishes them to the host before the flag it stores. A gate whose pages
// are all held fences nothing and stores no flag: its selection reaches the
// host with the kernel's other writes once the token's read is through, and
// it costs a token no system-scope fence a block. The gate's word is
// written by a copy the host queues, an agent outside the device's scopes,
// so its reads are at system scope; the wait spins on %globaltimer for its
// bound, backing off with nanosleep as the dependency wait does.
//
// Below sm_70 there are no scoped operations and no nanosleep: membar.sys
// and volatile accesses give the same order, and the spin does not sleep.

func gate(b *Buf, gw, bell, armed Reg, o ir.Op, sm int) {
	bound, flag := ir.GateBound(o)
	tid, g0, cur := b.Reg(B32), b.Reg(B32), b.Reg(B32)
	t0, t1 := b.Reg(B64), b.Reg(B64)
	notT0, idle, moved, late := b.Reg(Pred), b.Reg(Pred), b.Reg(Pred), b.Reg(Pred)
	done, spin, fault, landed := b.Label(), b.Label(), b.Label(), b.Label()
	ld, st, fence := "ld.volatile.global.u32", "st.volatile.global.u32", "membar.sys;"
	if sm >= 70 {
		ld, st, fence = "ld.relaxed.sys.global.u32", "st.relaxed.sys.global.u32", "fence.sc.sys;"
	}
	b.Op("bar.sync 0;")
	b.Op("mov.u32 %v,%%tid.x;", tid)
	b.Op("setp.ne.u32 %v,%v,0;", notT0, tid)
	b.Op("@%v bra %s;", notT0, done)
	b.Op("setp.eq.u32 %v,%v,0;", idle, armed)
	b.Op("@%v bra %s;", idle, done)
	b.Op("%s %v,[%v];", ld, g0, gw)
	b.Op(fence)
	b.Op("%s [%v+%d],%v;", st, bell, 4*flag, armed)
	b.Op("mov.u64 %v,%%globaltimer;", t0)
	b.Bind(spin)
	b.Op("%s %v,[%v];", ld, cur, gw)
	b.Op("setp.ne.u32 %v,%v,%v;", moved, cur, g0)
	b.Op("@%v bra %s;", moved, landed)
	b.Op("mov.u64 %v,%%globaltimer;", t1)
	b.Op("sub.u64 %v,%v,%v;", t1, t1, t0)
	b.Op("setp.ge.u64 %v,%v,%d;", late, t1, bound.Nanoseconds())
	b.Op("@%v bra %s;", late, fault)
	if sm >= 70 {
		b.Op("nanosleep.u32 64;")
	}
	b.Op("bra.uni %s;", spin)
	b.Bind(fault)
	b.Op("%s [%v+%d],1;", st, bell, 4*(flag+1))
	b.Bind(landed)
	if sm >= 70 {
		b.Op("fence.acq_rel.sys;")
	} else {
		b.Op("membar.sys;")
	}
	b.Bind(done)
	b.Op("bar.sync 0;")
}
