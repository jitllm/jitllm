package main

import (
	"flag"
	"fmt"
	"os"
	"sync"
	"time"

	"github.com/jitllm/jitllm/convert/modelstore"
	"github.com/jitllm/jitllm/format/jlm"
)

// importCmd converts a model store's model:tag into the models folder:
// `jitllm import <store-dir> <model:tag>`. A second import of the same
// layers converts nothing.
func importCmd(args []string) error {
	fs := flag.NewFlagSet("import", flag.ContinueOnError)
	outDir := fs.String("o", "", "the models folder the container lands in (default: the models folder every front end reads)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if err := misplacedFlag(fs); err != nil {
		return err
	}
	if fs.NArg() != 2 {
		return fmt.Errorf("usage: jitllm import [-o DIR] <store-dir> <model:tag>")
	}
	dir := *outDir
	if dir == "" {
		dir = defaultModelDir()
	}
	host, _ := os.Hostname()
	t0 := time.Now()
	res, err := modelstore.Import([]string{fs.Arg(0)}, fs.Arg(1), dir, jlm.Fingerprint{Host: host}, &sync.Mutex{})
	if err != nil {
		return err
	}
	if res.Converted {
		fmt.Fprintf(os.Stderr, "import   %s -> %s in %s\n", res.Name, res.Path, time.Since(t0).Round(time.Millisecond))
	} else {
		fmt.Fprintf(os.Stderr, "import   %s is %s already, from the same layers\n", res.Name, res.Path)
	}
	for _, n := range res.Notes {
		fmt.Fprintf(os.Stderr, "         %s\n", n)
	}
	return nil
}
