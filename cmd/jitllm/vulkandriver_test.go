package main

import (
	"strings"
	"testing"
)

// A command whose devices cannot be a Vulkan device makes no Vulkan instance:
// on NVIDIA an instance alone holds a context on the box's first card for its
// whole life, whichever card the command runs on.
func TestACommandThatCannotOpenVulkanLoadsNoDriver(t *testing.T) {
	for _, c := range []struct {
		args string
		want bool
	}{
		{"speed -devices cuda:0,cpu m.jlm", false},
		{"speed -devices=cuda:0,cpu -n 64 m.jlm", false},
		{"run --devices cuda m.jlm hello", false},
		{"run -devices cpu m.jlm hello", false},
		{"share a.jlm b.jlm", false}, // its default, cuda:0
		{"batch -devices hip:0 m.jlm hello", false},
		{"tokenize m.jlm hello", false},
		{"convert m.gguf", false},
		{"version", false},
		{"speed m.jlm", true}, // auto
		{"run -devices vulkan:6 m.jlm hello", true},
		{"run -devices cuda:0,vulkan:1,cpu m.jlm hello", true},
		{"verify -devices all m.jlm", true},
		{"embed -devices gpu m.jlm hello", true},
		{"batch m.jlm hello", true}, // its default, gpu:0
		{"redact m.jlm hello", true},
		{"hardware", true},
		{"doctor", true},
		{"probe -host=false", true},
	} {
		args := strings.Fields(c.args)
		if got := reachesVulkan(args); got != c.want {
			t.Errorf("jitllm %s: reaches Vulkan %v, want %v", c.args, got, c.want)
		}
		keep := vulkanDriver(args)
		if loaded := keep != nil; loaded != c.want {
			t.Errorf("jitllm %s: loads the Vulkan driver %v, want %v", c.args, loaded, c.want)
		}
		if keep != nil {
			(<-keep).Close()
		}
	}
}
