package engine

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"strings"
	"time"
)

// GPUClient speaks a compact binary protocol to the PyTorch CUDA sidecar.
// The sidecar keeps the per-cell weights resident in VRAM between generations.
type GPUClient struct {
	baseURL string
	client  *http.Client
}

func decodeJSONBody(r io.Reader, v any) error { return json.NewDecoder(r).Decode(v) }
func mathFloat32bits(v float32) uint32        { return math.Float32bits(v) }
func mathFloat32frombits(v uint32) float32    { return math.Float32frombits(v) }

func NewGPUClient(baseURL string) *GPUClient {
	return &GPUClient{baseURL: strings.TrimRight(baseURL, "/"), client: &http.Client{Timeout: 30 * time.Minute}}
}

func (g *GPUClient) Health() (map[string]any, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, http.MethodGet, g.baseURL+"/health", nil)
	resp, err := g.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return nil, fmt.Errorf("GPU worker health: %s: %s", resp.Status, strings.TrimSpace(string(b)))
	}
	var result map[string]any
	if err := decodeJSONBody(resp.Body, &result); err != nil {
		return nil, err
	}
	return result, nil
}

func (g *GPUClient) Initialize(weights []float32) error {
	cells := len(weights) / WeightCount
	if cells*WeightCount != len(weights) {
		return fmt.Errorf("invalid weight array length")
	}
	health, err := g.Health()
	if err != nil {
		return fmt.Errorf("query GPU before model upload: %w", err)
	}
	if free, ok := health["vramFreeBytes"].(float64); ok {
		bytesPerWeight := uint64(2)
		if health["precision"] == "fp32" {
			bytesPerWeight = 4
		}
		available := uint64(free)
		if loaded, ok := health["cellsLoaded"].(float64); ok && loaded > 0 {
			available += uint64(loaded) * WeightCount * bytesPerWeight
		}
		required := uint64(len(weights))*bytesPerWeight + 768*1024*1024
		if required > available {
			return fmt.Errorf("GPU memory estimate exceeds available VRAM: need about %s including workspace, available about %s; reduce grid size or use CPU", humanBytes(required), humanBytes(available))
		}
	}
	// NLW1 + cell_count + weight_count + dense little-endian float32 weights.
	header := make([]byte, 12)
	copy(header[:4], "NLW1")
	binary.LittleEndian.PutUint32(header[4:8], uint32(cells))
	binary.LittleEndian.PutUint32(header[8:12], uint32(WeightCount))
	reader, writer := io.Pipe()
	go func() {
		_, err := writer.Write(header)
		const chunkFloats = 1 << 16
		buf := make([]byte, chunkFloats*4)
		for off := 0; err == nil && off < len(weights); off += chunkFloats {
			end := off + chunkFloats
			if end > len(weights) {
				end = len(weights)
			}
			for i, v := range weights[off:end] {
				binary.LittleEndian.PutUint32(buf[i*4:], mathFloat32bits(v))
			}
			_, err = writer.Write(buf[:(end-off)*4])
		}
		_ = writer.CloseWithError(err)
	}()
	req, _ := http.NewRequest(http.MethodPost, g.baseURL+"/v1/initialize", reader)
	req.Header.Set("Content-Type", "application/octet-stream")
	req.ContentLength = int64(12 + len(weights)*4)
	resp, err := g.client.Do(req)
	if err != nil {
		return fmt.Errorf("initialize GPU worker: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return fmt.Errorf("initialize GPU worker: %s: %s", resp.Status, strings.TrimSpace(string(b)))
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	return nil
}

func (g *GPUClient) Infer(inputs []float32, cells int) ([]float32, error) {
	if len(inputs) != cells*InputSize {
		return nil, fmt.Errorf("invalid GPU input length")
	}
	body := make([]byte, 12+len(inputs)*4)
	copy(body[:4], "NLI1")
	binary.LittleEndian.PutUint32(body[4:8], uint32(cells))
	binary.LittleEndian.PutUint32(body[8:12], uint32(InputSize))
	for i, v := range inputs {
		binary.LittleEndian.PutUint32(body[12+i*4:], mathFloat32bits(v))
	}
	resp, err := g.client.Post(g.baseURL+"/v1/infer", "application/octet-stream", bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("GPU inference: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return nil, fmt.Errorf("GPU inference: %s: %s", resp.Status, strings.TrimSpace(string(b)))
	}
	want := 12 + cells*OutputSize*4
	out := make([]byte, want)
	if _, err := io.ReadFull(resp.Body, out); err != nil {
		return nil, fmt.Errorf("read GPU output: %w", err)
	}
	if string(out[:4]) != "NLO1" || int(binary.LittleEndian.Uint32(out[4:8])) != cells || int(binary.LittleEndian.Uint32(out[8:12])) != OutputSize {
		return nil, fmt.Errorf("invalid GPU output header")
	}
	values := make([]float32, cells*OutputSize)
	for i := range values {
		values[i] = mathFloat32frombits(binary.LittleEndian.Uint32(out[12+i*4:]))
	}
	return values, nil
}

func (g *GPUClient) PatchChildren(patches []CellWeightPatch) error {
	// NLP2: count, then records(target, parent, changed_weights, [index,value]*).
	var size int64 = 8
	for _, p := range patches {
		size += int64(12 + len(p.Changes)*8)
	}
	if size > int64(^uint(0)>>1) {
		return fmt.Errorf("GPU child patch too large")
	}
	body := make([]byte, int(size))
	copy(body[:4], "NLP2")
	binary.LittleEndian.PutUint32(body[4:8], uint32(len(patches)))
	off := 8
	for _, patch := range patches {
		binary.LittleEndian.PutUint32(body[off:off+4], uint32(patch.Target))
		off += 4
		binary.LittleEndian.PutUint32(body[off:off+4], uint32(patch.Parent))
		off += 4
		binary.LittleEndian.PutUint32(body[off:off+4], uint32(len(patch.Changes)))
		off += 4
		for _, change := range patch.Changes {
			binary.LittleEndian.PutUint32(body[off:off+4], uint32(change.Index))
			off += 4
			binary.LittleEndian.PutUint32(body[off:off+4], mathFloat32bits(change.Value))
			off += 4
		}
	}
	resp, err := g.client.Post(g.baseURL+"/v1/patch", "application/octet-stream", bytes.NewReader(body))
	if err != nil {
		return fmt.Errorf("GPU weight patch: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return fmt.Errorf("GPU weight patch: %s: %s", resp.Status, strings.TrimSpace(string(b)))
	}
	return nil
}

func humanBytes(n uint64) string {
	const gib = 1024 * 1024 * 1024
	return fmt.Sprintf("%.2f GiB", float64(n)/gib)
}
