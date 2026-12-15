package gguf

import (
	"strings"
	"testing"
)

func TestOpenRefusesADirectory(t *testing.T) {
	dir := t.TempDir()
	_, err := Open(dir)
	if err == nil || !strings.Contains(err.Error(), "is a directory") {
		t.Fatalf("Open(%s) = %v, want a refusal naming the directory", dir, err)
	}
}
