package composer

import (
	"reflect"
	"strconv"
)

// A form a kernel cache keeps is its codes, read back whole or not at all
// (kcache). The name it is kept under is the build's, the device's and the
// request's words: Key's words, every function among them by its place in
// the build's text, and the registry's CallWork, which the codes carry and
// the Key does not.

// kept is the codes the kernel cache holds for the request words state, false
// where it holds none or what it holds does not read back.
func (r *Registry) kept(words []uint64) ([]Code, bool) {
	if r.kernels == nil {
		return nil, false
	}
	var codes []Code
	if !r.kernels.Load(r.kernels.Name(r.keptDevice(), words), &codes) {
		return nil, false
	}
	return codes, true
}

// keep writes formation f to the kernel cache, where r keeps one and f was
// formed here rather than read from it: only codes that read back as they
// are, so a field the encoding does not carry keeps the form out of the
// cache rather than in it changed.
func (r *Registry) keep(words []uint64, f *formed) {
	if r.kernels == nil || f.loaded || f.err != nil {
		return
	}
	if r.kernels.Keep(r.kernels.Name(r.keptDevice(), words), f.codes) != nil {
		r.cache.unkept.Add(1)
	}
}

// keptDevice is the device r forms for as the kernel cache names it, with
// the registry's CallWork.
func (r *Registry) keptDevice() string {
	return r.kernelDevice + "|callwork=" + strconv.FormatUint(codeWord(reflect.ValueOf(r.CallWork)), 16)
}

// Loaded is the requests r and the registries sharing its cache read from a
// kernel cache rather than formed (SetKernelCache).
func (r *Registry) Loaded() int64 {
	if r.cache == nil {
		return 0
	}
	return r.cache.loaded.Load()
}

// Unkept is the requests r and the registries sharing its cache formed and
// could not keep in their kernel cache: codes that do not read back as they
// are, or a write that failed.
func (r *Registry) Unkept() int64 {
	if r.cache == nil {
		return 0
	}
	return r.cache.unkept.Load()
}
