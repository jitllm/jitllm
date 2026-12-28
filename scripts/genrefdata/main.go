// Command genrefdata writes the reference set's manifest
// (internal/testmodels/refdata_sums.go) from the tree it runs in:
//
//	go run ./scripts/genrefdata
//
// Run it after a script rewrites a golden; testmodels.TestTheManifestIsTheTree
// fails until it has.
package main

import (
	"fmt"
	"os"

	"github.com/jitllm/jitllm/internal/testmodels/refset"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "genrefdata:", err)
		os.Exit(1)
	}
}

func run() error {
	fs, err := refset.Files(".")
	if err != nil {
		return err
	}
	b, err := refset.Render(fs)
	if err != nil {
		return err
	}
	return os.WriteFile(refset.Manifest, b, 0o644)
}
