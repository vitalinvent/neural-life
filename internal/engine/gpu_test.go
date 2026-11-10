package engine

import (
	"encoding/binary"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestGPUClientProtocolAndEngineStep(t *testing.T) {
	var initialized, inferred bool
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/initialize":
			body, err := io.ReadAll(r.Body)
			if err != nil {
				t.Error(err)
				return
			}
			if len(body) < 12 || string(body[:4]) != "NLW1" {
				t.Errorf("bad initialize header")
			}
			if got := int(binary.LittleEndian.Uint32(body[8:12])); got != WeightCount {
				t.Errorf("weight count %d", got)
			}
			initialized = true
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"ok":true}`))
		case "/health":
			_ = json.NewEncoder(w).Encode(map[string]any{"ok": true, "device": "Test GPU", "precision": "fp16"})
		case "/v1/infer":
			body, err := io.ReadAll(r.Body)
			if err != nil {
				t.Error(err)
				return
			}
			if len(body) < 12 || string(body[:4]) != "NLI1" {
				t.Errorf("bad infer header")
			}
			cells := binary.LittleEndian.Uint32(body[4:8])
			if int(binary.LittleEndian.Uint32(body[8:12])) != InputSize {
				t.Errorf("input size mismatch")
			}
			inferred = true
			out := make([]byte, 12+int(cells)*OutputSize*4)
			copy(out[:4], "NLO1")
			binary.LittleEndian.PutUint32(out[4:8], cells)
			binary.LittleEndian.PutUint32(out[8:12], OutputSize)
			w.Header().Set("Content-Type", "application/octet-stream")
			_, _ = w.Write(out)
		case "/v1/patch":
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"ok":true}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	cfg := testConfig(t.TempDir())
	cfg.BackendMode = "gpu"
	cfg.GPUURL = server.URL
	e, err := New(cfg, 1000)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	if !initialized {
		t.Fatal("GPU initialization was not called")
	}
	if got := e.Status().Backend; got != "CUDA" {
		t.Fatalf("backend = %q", got)
	}
	if err := e.Step(); err != nil {
		t.Fatal(err)
	}
	if !inferred {
		t.Fatal("GPU inference was not called")
	}
	if got := e.Status().Generation; got != 1 {
		t.Fatalf("generation = %d", got)
	}
}
