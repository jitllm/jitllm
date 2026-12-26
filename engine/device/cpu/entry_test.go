//go:build amd64 || arm64

package cpu

import "testing"

// BenchmarkCallEntry is an empty kernel's call through each entry.
func BenchmarkCallEntry(b *testing.B) {
	code := mustMap(b, spinCode(b))
	defer code.Close()
	args := Args{Rows: 1}
	b.Run("direct", func(b *testing.B) {
		for b.Loop() {
			code.Call(&args)
		}
	})
	b.Run("syscall", func(b *testing.B) {
		for b.Loop() {
			code.CallLong(&args)
		}
	})
}
