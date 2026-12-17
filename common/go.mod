module github.com/jitllm/jitllm/common

go 1.27.0

require (
	connectrpc.com/connect v1.21.0
	github.com/jitllm/jitllm v0.0.0
	github.com/jitllm/jitllm/server v0.0.0
)

require (
	github.com/go-webgpu/goffi v0.6.10-0.20261215003138-42ff639e7af8 // indirect
	github.com/samyfodil/jit v0.1.0 // indirect
	golang.org/x/image v0.45.0 // indirect
	golang.org/x/net v0.59.0 // indirect
	golang.org/x/text v0.42.0 // indirect
	google.golang.org/protobuf v1.36.12 // indirect
)

replace github.com/jitllm/jitllm => ../

replace github.com/jitllm/jitllm/server => ../server
