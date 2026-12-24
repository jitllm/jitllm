package main

import (
	"fmt"
	"os"
	"strings"
	"testing"
	"time"
)

// Two merges each added a -text flag to `speed`, one for -ttft's prompt file
// and one for -depth's history file. Go's flag package panics at registration
// on a repeated name, so `jitllm speed` panicked on every invocation while
// `go build` and `go vet` both stayed clean: a duplicate flag is a run-time
// fault in code neither tool executes.
//
// Every subcommand registers its flags here. -h makes each one stop at parse
// time, so the body never runs and no model is needed.
func TestEverySubcommandRegistersItsFlags(t *testing.T) {
	cmds := map[string]func([]string) error{
		"bench":    benchCmd,
		"run":      runCmd,
		"batch":    batchCmd,
		"share":    shareCmd,
		"speed":    func(a []string) error { return speedCmd(time.Now(), a) },
		"verify":   verifyCmd,
		"tokenize": tokenizeCmd,
		"convert":  convertCmd,
		"upgrade":  upgradeCmd,
		"import":   importCmd,
		"library":  libraryCmd,
		"embed":    embedCmd,
		"decide":   decideCmd,
		"tag":      func(a []string) error { return tagCmd(a, false) },
		"redact":   func(a []string) error { return tagCmd(a, true) },
	}
	for name, cmd := range cmds {
		t.Run(name, func(t *testing.T) {
			// A command may use flag.ExitOnError, so -h legitimately calls
			// os.Exit, which the test harness reports as a panic. Only a
			// registration failure is this gate's business.
			defer func() {
				r := recover()
				if r == nil {
					return
				}
				if msg := fmt.Sprint(r); strings.Contains(msg, "flag redefined") {
					t.Fatalf("VIOLATION: `jitllm %s` defines a flag twice, so it panics on every invocation: %v", name, r)
				}
			}()
			devnull, err := os.OpenFile(os.DevNull, os.O_WRONLY, 0)
			if err != nil {
				t.Fatal(err)
			}
			defer devnull.Close()
			stdout, stderr := os.Stdout, os.Stderr
			os.Stdout, os.Stderr = devnull, devnull
			defer func() { os.Stdout, os.Stderr = stdout, stderr }()
			// -h is flag.ErrHelp, which a command may return, print or swallow.
			// Only a panic is a failure here.
			if err := cmd([]string{"-h"}); err != nil && !strings.Contains(err.Error(), "help") {
				_ = err
			}
		})
	}
}
