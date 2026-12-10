package main

import (
	"fmt"
	"io"
	"os"

	"github.com/jitllm/jitllm/convert"
	"github.com/jitllm/jitllm/format/jlm"
)

// upgradeCmd brings each container to this build's version through the
// format's migrations (jlm.Upgrade): in place where a version changed only
// the version word, rewritten from its own pages where it changed tensors.
// A container written before the converter stated its activations, or the
// parts outside its blocks, has them stated from its own config and tensors
// (convert.StateStored). The source the container was converted from is not
// needed.
func upgradeCmd(args []string) error {
	for _, path := range args {
		if err := upgrade(path, os.Stdout); err != nil {
			return err
		}
	}
	return nil
}

// upgrade is upgradeCmd for one container, saying what it did on w.
func upgrade(path string, w io.Writer) error {
	from, err := jlm.Upgrade(path, convert.LegacyStated)
	if err != nil {
		return err
	}
	stated, err := jlm.Restate(path, convert.StateStored)
	if err != nil {
		return fmt.Errorf("stating what %s lacks: %w", path, err)
	}
	switch {
	case from != jlm.Version:
		fmt.Fprintf(w, "%s upgraded from version %d to %d\n", path, from, jlm.Version)
	case !stated:
		fmt.Fprintf(w, "%s is already version %d\n", path, jlm.Version)
	}
	if stated {
		fmt.Fprintf(w, "%s states what it lacked (its activations, its parts outside the blocks or its pooled keys' history)\n", path)
	}
	return nil
}
