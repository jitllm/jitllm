package main

import (
	"path"
	"strings"
	"testing"
)

// TestRaceSplitIsInRacePkgs holds raceSplit to racePkgs: a package dealt
// across the parts that no racePkgs pattern names is never listed, so no part
// runs it and the job stays green.
//
// VIOLATION SIGNATURE: "github.com/jitllm/jitllm/composer" in raceSplit,
// "raceSplit's github.com/jitllm/jitllm/composer is in no racePkgs pattern".
func TestRaceSplitIsInRacePkgs(t *testing.T) {
	for _, pkg := range raceSplit() {
		named := false
		for dir, patterns := range racePkgs() {
			mod := path.Join("github.com/jitllm/jitllm", dir)
			for _, p := range patterns {
				full := path.Join(mod, p)
				if prefix, ok := strings.CutSuffix(full, "/..."); ok {
					named = named || pkg == prefix || strings.HasPrefix(pkg, prefix+"/")
				} else {
					named = named || pkg == full
				}
			}
		}
		if !named {
			t.Errorf("raceSplit's %s is in no racePkgs pattern", pkg)
		}
	}
}
