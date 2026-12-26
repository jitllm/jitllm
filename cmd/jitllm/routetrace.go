package main

import (
	"encoding/binary"
	"math"
	"os"
	"sync"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/cpudev"
)

// routeMagic opens each record of a routing trace.
const routeMagic = 0x32525452 // "RTR2"

// routeTrace writes every routed call of the CPU device to a file, a record
// a call, little-endian: magic, block, rows n, picks k a row, the router's
// input width w and product width e (each 0 where the form held none),
// flags (1: a decode step's call), then n positions, n*k picks, n*w input
// floats and n*e product floats (cpudev.Routed). Each record is one write, so a
// run cut short leaves whole records behind it.
type routeTrace struct {
	mu  sync.Mutex
	f   *os.File
	buf []byte
	err error
}

// routeTraceOpts is JITLLM_ROUTE_TRACE=<file>: the instance's routing,
// traced into file (engine.WithRouteTrace). It runs on the CPU device only:
// pair it with -devices cpu.
func routeTraceOpts() ([]engine.Option, error) {
	path := os.Getenv("JITLLM_ROUTE_TRACE")
	if path == "" {
		return nil, nil
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return nil, err
	}
	t := &routeTrace{f: f}
	return []engine.Option{engine.WithRouteTrace(t.record)}, nil
}

func (t *routeTrace) record(r *cpudev.Routed) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.err != nil {
		return
	}
	w, e := r.Width, r.E
	if r.In == nil {
		w = 0
	}
	if r.Out == nil {
		e = 0
	}
	var flags uint32
	if r.Step {
		flags = 1
	}
	b := t.buf[:0]
	for _, v := range [7]uint32{routeMagic, uint32(r.Li), uint32(r.N), uint32(r.K), uint32(w), uint32(e), flags} {
		b = binary.LittleEndian.AppendUint32(b, v)
	}
	for i := range r.N {
		var p uint32
		if i < len(r.Pos) {
			p = r.Pos[i]
		}
		b = binary.LittleEndian.AppendUint32(b, p)
	}
	for _, x := range r.Picks[:r.N*r.K] {
		b = binary.LittleEndian.AppendUint32(b, x)
	}
	for _, x := range r.In[:r.N*w] {
		b = binary.LittleEndian.AppendUint32(b, math.Float32bits(x))
	}
	for _, x := range r.Out[:r.N*e] {
		b = binary.LittleEndian.AppendUint32(b, math.Float32bits(x))
	}
	t.buf = b
	if _, err := t.f.Write(b); err != nil {
		t.err = err
		os.Stderr.WriteString("jitllm: routing trace: " + err.Error() + "\n")
	}
}
