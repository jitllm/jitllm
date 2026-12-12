//go:build !linux

package offheap

// MappingName is what the mappings are called where the kernel names them
// (name_linux.go); here nothing names them.
const MappingName = "jitllm"

func name(b []byte) {}
