package main

import (
	"strings"
	"testing"
)

// Two merges each added a -text flag to `speed`, one for -ttft's prompt file
// and one for -depth's history file. Go's flag package panics at registration
// on a repeated name, so `jitllm speed` panicked on every invocation while
// `go build` and `go vet` both stayed clean: a duplicate flag is a run-time
// fault in code neither tool executes.
//
// Every subcommand that takes flags registers them here, `jitllm <name> -h`
// run as a child (cli): -h stops each at parse time, so the body never runs
// and no model is needed. A flag set built with ExitOnError exits at -h, and
// in a child that ends the child alone -- called in this process it ended the
// test binary with status 0 wherever the binary ran without go test's
// -test.paniconexit0, and every test after it with it, unreported.
func TestEverySubcommandRegistersItsFlags(t *testing.T) {
	for _, name := range []string{"bench", "run", "batch", "share", "speed", "verify", "tokenize", "convert",
		"import", "library", "embed", "decide", "tag", "redact", "doctor", "probe", "capabilities"} {
		t.Run(name, func(t *testing.T) {
			code, stdout, stderr := cli(t, name, "-h")
			out := stdout + stderr
			if strings.Contains(out, "flag redefined") {
				t.Fatalf("VIOLATION: `jitllm %s` defines a flag twice, so it panics on every invocation:\n%s", name, out)
			}
			if strings.Contains(out, "panic:") {
				t.Fatalf("`jitllm %s -h` panicked (status %d):\n%s", name, code, out)
			}
			if !strings.Contains(strings.ToLower(out), "usage") {
				t.Fatalf("`jitllm %s -h` printed no usage (status %d): its flags were never parsed:\n%s", name, code, out)
			}
		})
	}
}
