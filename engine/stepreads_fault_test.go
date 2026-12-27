//go:build jitllmfault && (amd64 || arm64)

package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
)

// TestAJointStepReadingItsWidthIsSeen is TestAJointStepReadsBackItsOwnRows'
// violation: a joint step reads every stream back at its scratch's rows
// ("readwidth"), and its reads pass the same tokens' alone.
func TestAJointStepReadingItsWidthIsSeen(t *testing.T) {
	m, _, opts := openQ4E(t, "synth-qwen4exp")
	defer m.Close()
	ran := 0
	for _, dev := range stepDevices() {
		t.Run(dev, func(t *testing.T) {
			var faults gpu.Faults
			faults.SetRowsFault("readwidth")
			r := jointReads(t, m, dev, opts, gpu.WithFaults(&faults))
			ran++
			if r.readJoint <= r.readAlone {
				t.Fatalf("the joint steps read back every stream at the scratch's rows and %d bytes, the same tokens alone %d: "+
					"the gate cannot see it", r.readJoint, r.readAlone)
			}
		})
	}
	if ran == 0 {
		t.Fatal("no device ran")
	}
}
