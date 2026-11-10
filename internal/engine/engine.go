package engine

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"sort"
	"sync"
	"time"
)

const (
	InputSize   = 29
	HiddenSize  = 64
	OutputSize  = 27
	WeightCount = InputSize*HiddenSize + HiddenSize + HiddenSize*OutputSize + OutputSize
)

var ErrCellOutOfRange = errors.New("cell id out of range")

type Config struct {
	Width             int     `json:"width"`
	Height            int     `json:"height"`
	Workers           int     `json:"workers"`
	InitialDensity    float64 `json:"initialDensity"`
	TargetTPS         float64 `json:"targetTPS"`
	MutationRate      float64 `json:"mutationRate"`
	MutationStrength  float64 `json:"mutationStrength"`
	SurvivalThreshold float64 `json:"survivalThreshold"`
	BirthThreshold    float64 `json:"birthThreshold"`
	EnergyDrain       float64 `json:"energyDrain"`
	EnergyRecovery    float64 `json:"energyRecovery"`
	BackendMode       string  `json:"backendMode"`
	GPUURL            string  `json:"gpuUrl"`
	Seed              int64   `json:"seed"`
	CheckpointDir     string  `json:"checkpointDir"`
}

type CellState struct {
	Alive  bool
	Energy float32
	Age    uint32
	Memory [16]float32
}

type WeightChange struct {
	Index int
	Value float32
}
type CellWeightPatch struct {
	Target  int
	Parent  int
	Changes []WeightChange
}

type Status struct {
	Running           bool    `json:"running"`
	Generation        uint64  `json:"generation"`
	Width             int     `json:"width"`
	Height            int     `json:"height"`
	Cells             int     `json:"cells"`
	Alive             int     `json:"alive"`
	Workers           int     `json:"workers"`
	TargetTPS         float64 `json:"targetTps"`
	LastStepMS        float64 `json:"lastStepMs"`
	ModelBytes        int     `json:"modelBytesPerCell"`
	TotalModelBytes   uint64  `json:"totalModelBytes"`
	MutationRate      float64 `json:"mutationRate"`
	MutationStrength  float64 `json:"mutationStrength"`
	SurvivalThreshold float64 `json:"survivalThreshold"`
	BirthThreshold    float64 `json:"birthThreshold"`
	EnergyDrain       float64 `json:"energyDrain"`
	EnergyRecovery    float64 `json:"energyRecovery"`
	Backend           string  `json:"backend"`
	GPUDevice         string  `json:"gpuDevice,omitempty"`
	GPUPrecision      string  `json:"gpuPrecision,omitempty"`
	GPUReason         string  `json:"gpuReason,omitempty"`
	ActualTPS         float64 `json:"actualTps"`
}

type CellInfo struct {
	ID            int       `json:"id"`
	X             int       `json:"x"`
	Y             int       `json:"y"`
	Alive         bool      `json:"alive"`
	Energy        float32   `json:"energy"`
	Age           uint32    `json:"age"`
	Memory        []float32 `json:"memory"`
	WeightCount   int       `json:"weightCount"`
	MeanAbsWeight float64   `json:"meanAbsWeight"`
	MinWeight     float32   `json:"minWeight"`
	MaxWeight     float32   `json:"maxWeight"`
	FirstWeights  []float32 `json:"firstWeights"`
}

type Engine struct {
	mu               sync.RWMutex
	checkpointMu     sync.Mutex
	cfg              Config
	maxCells         int
	states           []CellState
	nextStates       []CellState
	weights          []float32
	birthScore       []float32
	birthDir         []uint8
	generation       uint64
	alive            int
	running          bool
	lastStep         time.Duration
	lastGenerationAt time.Time
	actualTPS        float64
	gpu              *GPUClient
	gpuReady         bool
	gpuDevice        string
	gpuPrecision     string
	gpuReason        string
	gpuRetryAt       time.Time
	closed           chan struct{}
	wake             chan struct{}
}

func WeightCountPerCell() int { return WeightCount }
func CellModelBytes() int     { return WeightCount*4 + 1 + 4 + 4 + 16*4 }

func New(cfg Config, maxCells int) (*Engine, error) {
	if maxCells <= 0 {
		maxCells = 1_000_000
	}
	cfg = normalizeConfig(cfg)
	if err := validateConfig(cfg, maxCells); err != nil {
		return nil, err
	}
	e := &Engine{cfg: cfg, maxCells: maxCells, closed: make(chan struct{}), wake: make(chan struct{}, 1)}
	if cfg.GPUURL != "" && cfg.BackendMode != "cpu" {
		e.gpu = NewGPUClient(cfg.GPUURL)
	}
	if err := e.allocateAndSeed(cfg); err != nil {
		return nil, err
	}
	if e.gpu != nil {
		if err := e.initializeGPU(); err != nil {
			e.gpuReason = err.Error()
			e.gpuRetryAt = time.Now().Add(10 * time.Second)
			if cfg.BackendMode == "gpu" {
				return nil, err
			}
		}
	} else if cfg.BackendMode == "gpu" {
		return nil, errors.New("GPU mode requested but LIFE_GPU_URL is empty")
	}
	go e.runLoop()
	return e, nil
}

func normalizeConfig(c Config) Config {
	if c.Workers <= 0 {
		c.Workers = runtime.NumCPU()
	}
	if c.TargetTPS <= 0 {
		c.TargetTPS = 5
	}
	if c.CheckpointDir == "" {
		c.CheckpointDir = "./checkpoints"
	}
	if c.BackendMode == "" {
		c.BackendMode = "auto"
	}
	return c
}

func validateConfig(c Config, maxCells int) error {
	if c.Width < 4 || c.Height < 4 {
		return fmt.Errorf("width and height must be >= 4")
	}
	if c.Width > 8192 || c.Height > 8192 {
		return fmt.Errorf("width and height must be <= 8192")
	}
	if c.Width > maxCells/c.Height {
		return fmt.Errorf("grid has more than LIFE_MAX_CELLS=%d cells", maxCells)
	}
	if c.Workers < 1 || c.Workers > 512 {
		return fmt.Errorf("workers must be between 1 and 512")
	}
	if math.IsNaN(c.InitialDensity) || math.IsInf(c.InitialDensity, 0) || c.InitialDensity < 0 || c.InitialDensity > 1 {
		return fmt.Errorf("initialDensity must be between 0 and 1")
	}
	if math.IsNaN(c.TargetTPS) || math.IsInf(c.TargetTPS, 0) || c.TargetTPS < 0.1 || c.TargetTPS > 1000 {
		return fmt.Errorf("targetTPS must be between 0.1 and 1000")
	}
	if math.IsNaN(c.MutationRate) || math.IsInf(c.MutationRate, 0) || c.MutationRate < 0 || c.MutationRate > 0.1 {
		return fmt.Errorf("mutationRate must be between 0 and 0.1")
	}
	if math.IsNaN(c.MutationStrength) || c.MutationStrength < 0 || c.MutationStrength > 2 {
		return fmt.Errorf("mutationStrength must be between 0 and 2")
	}
	if math.IsNaN(c.SurvivalThreshold) || c.SurvivalThreshold < -1 || c.SurvivalThreshold > 1 {
		return fmt.Errorf("survivalThreshold must be between -1 and 1")
	}
	if math.IsNaN(c.BirthThreshold) || c.BirthThreshold < 0 || c.BirthThreshold > 1 {
		return fmt.Errorf("birthThreshold must be between 0 and 1")
	}
	if math.IsNaN(c.EnergyDrain) || c.EnergyDrain < 0 || c.EnergyDrain > 0.1 {
		return fmt.Errorf("energyDrain must be between 0 and 0.1")
	}
	if math.IsNaN(c.EnergyRecovery) || c.EnergyRecovery < 0 || c.EnergyRecovery > 0.1 {
		return fmt.Errorf("energyRecovery must be between 0 and 0.1")
	}
	if c.BackendMode != "auto" && c.BackendMode != "cpu" && c.BackendMode != "gpu" {
		return fmt.Errorf("backendMode must be auto, cpu, or gpu")
	}
	return nil
}

func (e *Engine) allocateAndSeed(cfg Config) error {
	n := cfg.Width * cfg.Height
	if n > e.maxCells {
		return fmt.Errorf("grid has %d cells; maximum is %d", n, e.maxCells)
	}
	states := make([]CellState, n)
	weights := make([]float32, n*WeightCount)
	var alive int
	for i := 0; i < n; i++ {
		r := newRNG(uint64(cfg.Seed) ^ (uint64(i+1) * 0x9e3779b97f4a7c15))
		base := i * WeightCount
		initNetwork(weights[base:base+WeightCount], &r)
		states[i].Energy = 0.08 + r.float32()*0.12
		if r.float32() < float32(cfg.InitialDensity) {
			states[i].Alive = true
			states[i].Energy = 0.55 + r.float32()*0.45
			alive++
		}
	}
	e.cfg = cfg
	e.states = states
	e.nextStates = make([]CellState, n)
	e.weights = weights
	e.birthScore = make([]float32, n)
	e.birthDir = make([]uint8, n)
	e.generation = 0
	e.alive = alive
	e.lastStep = 0
	e.lastGenerationAt = time.Time{}
	e.actualTPS = 0
	return nil
}

func (e *Engine) runLoop() {
	for {
		select {
		case <-e.closed:
			return
		default:
		}
		// Consume stale notifications before inspecting the current state. A pause
		// or configuration change is represented by the protected fields below.
		select {
		case <-e.wake:
		default:
		}
		e.tryReconnectGPU()
		executed, err := e.runStep()
		if !executed {
			select {
			case <-e.closed:
				return
			case <-e.wake:
				continue
			}
		}
		if err != nil {
			if !e.waitOrWake(100 * time.Millisecond) {
				return
			}
			continue
		}
		e.mu.RLock()
		tps, lastStep := e.cfg.TargetTPS, e.lastStep
		e.mu.RUnlock()
		period := time.Duration(float64(time.Second) / tps)
		if wait := period - lastStep; wait > 0 {
			if !e.waitOrWake(wait) {
				return
			}
		}
	}
}

func (e *Engine) waitOrWake(d time.Duration) bool {
	if d <= 0 {
		return true
	}
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-e.closed:
		return false
	case <-e.wake:
		return true
	case <-timer.C:
		return true
	}
}

func (e *Engine) signalWake() {
	select {
	case e.wake <- struct{}{}:
	default:
	}
}

func (e *Engine) Close() {
	select {
	case <-e.closed:
	default:
		close(e.closed)
	}
}

func (e *Engine) Start() {
	e.mu.Lock()
	e.running = true
	e.mu.Unlock()
	e.signalWake()
}

// Pause waits for the current generation to finish, so checkpointing never sees a half-written generation.
func (e *Engine) Pause() {
	e.mu.Lock()
	e.running = false
	e.mu.Unlock()
	e.signalWake()
}

func (e *Engine) Step() error {
	_, err := e.executeStep(false)
	return err
}

func (e *Engine) runStep() (bool, error) {
	return e.executeStep(true)
}

func (e *Engine) executeStep(requireRunning bool) (bool, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if requireRunning && !e.running {
		return false, nil
	}
	started := time.Now()
	if err := e.stepLocked(); err != nil {
		return true, err
	}
	e.lastStep = time.Since(started)
	now := time.Now()
	if !e.lastGenerationAt.IsZero() {
		elapsed := now.Sub(e.lastGenerationAt).Seconds()
		if elapsed > 0 {
			e.actualTPS = 1 / elapsed
		}
	}
	e.lastGenerationAt = now
	return true, nil
}

func (e *Engine) stepLocked() error {
	if len(e.states) == 0 {
		return errors.New("engine has no cells")
	}
	if e.gpuReady {
		if err := e.stepGPU(); err == nil {
			return nil
		} else {
			e.gpuReady = false
			e.gpuReason = err.Error()
			e.gpuRetryAt = time.Now().Add(10 * time.Second)
			if e.cfg.BackendMode == "gpu" {
				return err
			}
		}
	}
	return e.stepCPU()
}

func (e *Engine) stepCPU() error {
	n := len(e.states)
	workers := e.cfg.Workers
	if workers > n {
		workers = n
	}
	chunk := (n + workers - 1) / workers
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		start, end := w*chunk, (w+1)*chunk
		if end > n {
			end = n
		}
		if start >= end {
			continue
		}
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			var input [InputSize]float32
			var hidden [HiddenSize]float32
			var output [OutputSize]float32
			for id := start; id < end; id++ {
				e.computeCell(id, &input, &hidden, &output)
			}
		}(start, end)
	}
	wg.Wait()
	e.resolveBirths(false)
	e.finishGeneration()
	return nil
}

func (e *Engine) stepGPU() error {
	n := len(e.states)
	inputs := make([]float32, n*InputSize)
	workers := e.cfg.Workers
	if workers > n {
		workers = n
	}
	chunk := (n + workers - 1) / workers
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		start, end := w*chunk, (w+1)*chunk
		if end > n {
			end = n
		}
		if start >= end {
			continue
		}
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			for id := start; id < end; id++ {
				e.buildInput(id, inputs[id*InputSize:(id+1)*InputSize])
			}
		}(start, end)
	}
	wg.Wait()
	outputs, err := e.gpu.Infer(inputs, n)
	if err != nil {
		return err
	}
	for id := 0; id < n; id++ {
		e.applyOutput(id, outputs[id*OutputSize:(id+1)*OutputSize])
	}
	patches := e.resolveBirths(true)
	if len(patches) > 0 {
		if err := e.gpu.PatchChildren(patches); err != nil {
			// Reinitialize from the authoritative host copy. If this fails, this
			// generation is still valid and auto mode continues on CPU next step.
			if initErr := e.gpu.Initialize(e.weights); initErr != nil {
				e.gpuReady = false
				e.gpuReason = fmt.Sprintf("patch failed: %v; reinitialize failed: %v", err, initErr)
				e.gpuRetryAt = time.Now().Add(10 * time.Second)
			}
		}
	}
	e.finishGeneration()
	return nil
}

func (e *Engine) resolveBirths(syncGPU bool) []CellWeightPatch {
	// Deterministic arbitration: lowest parent ID wins a contested empty cell.
	patches := make([]CellWeightPatch, 0, 128)
	for id := 0; id < len(e.states); id++ {
		if !e.states[id].Alive || !e.nextStates[id].Alive || e.birthScore[id] < float32(e.cfg.BirthThreshold) || e.nextStates[id].Energy < 0.28 {
			continue
		}
		for k := 0; k < 8; k++ {
			d := (int(e.birthDir[id]) + k) % 8
			target, ok := e.neighborID(id, d)
			if !ok || e.nextStates[target].Alive {
				continue
			}
			copy(e.weights[target*WeightCount:(target+1)*WeightCount], e.weights[id*WeightCount:(id+1)*WeightCount])
			var changes []WeightChange
			changes = e.mutateChild(target, id, syncGPU)
			parent := e.nextStates[id]
			e.nextStates[target] = CellState{Alive: true, Energy: 0.42, Age: 0, Memory: parent.Memory}
			e.nextStates[id].Energy = clamp01(parent.Energy - 0.08)
			if syncGPU {
				patches = append(patches, CellWeightPatch{Target: target, Parent: id, Changes: changes})
			}
			break
		}
	}
	return patches
}

func (e *Engine) finishGeneration() {
	e.states, e.nextStates = e.nextStates, e.states
	e.generation++
	e.alive = 0
	for i := range e.states {
		if e.states[i].Alive {
			e.alive++
		}
	}
}

func (e *Engine) computeCell(id int, input *[InputSize]float32, hidden *[HiddenSize]float32, output *[OutputSize]float32) {
	e.buildInput(id, input[:])
	base := id * WeightCount
	forward(e.weights[base:base+WeightCount], input, hidden, output)
	e.applyOutput(id, output[:])
}

func (e *Engine) buildInput(id int, input []float32) {
	state := e.states[id]
	neighborCount := 0
	energySum := float32(0)
	for d := 0; d < 8; d++ {
		input[3+d] = 0
	}
	for d := 0; d < 8; d++ {
		j, ok := e.neighborID(id, d)
		if !ok {
			continue
		}
		if e.states[j].Alive {
			neighborCount++
			energySum += e.states[j].Energy
			input[3+d] = 1
		}
	}
	meanEnergy := float32(0)
	if neighborCount > 0 {
		meanEnergy = energySum / float32(neighborCount)
	}
	input[0] = 0
	if state.Alive {
		input[0] = 1
	}
	input[1] = state.Energy
	input[2] = float32(state.Age) / (float32(state.Age) + 1000)
	input[11] = meanEnergy
	input[12] = float32(neighborCount) / 8
	for i := 0; i < 16; i++ {
		input[13+i] = state.Memory[i]
	}
}

func (e *Engine) applyOutput(id int, output []float32) {
	state := e.states[id]
	next := state
	for i := 0; i < 16; i++ {
		next.Memory[i] = output[2+i]
	}
	if state.Alive {
		next.Energy = clamp01(state.Energy + output[1]*0.018 - float32(e.cfg.EnergyDrain))
		next.Age = state.Age + 1
		next.Alive = output[0] > float32(e.cfg.SurvivalThreshold) && next.Energy > 0.015
	} else {
		next.Alive = false
		next.Energy = min32(1, state.Energy+float32(e.cfg.EnergyRecovery))
	}
	e.nextStates[id] = next
	e.birthScore[id] = 0
	e.birthDir[id] = 0
	if state.Alive && next.Alive {
		e.birthScore[id] = (output[18] + 1) * 0.5
		best := 0
		for k := 1; k < 8; k++ {
			if output[19+k] > output[19+best] {
				best = k
			}
		}
		e.birthDir[id] = uint8(best)
	}
}

func forward(w []float32, input *[InputSize]float32, hidden *[HiddenSize]float32, output *[OutputSize]float32) {
	w1 := w[:HiddenSize*InputSize]
	b1 := w[HiddenSize*InputSize : HiddenSize*InputSize+HiddenSize]
	w2Start := HiddenSize*InputSize + HiddenSize
	w2 := w[w2Start : w2Start+OutputSize*HiddenSize]
	b2 := w[w2Start+OutputSize*HiddenSize:]
	for h := 0; h < HiddenSize; h++ {
		sum := b1[h]
		row := w1[h*InputSize : (h+1)*InputSize]
		for j := 0; j < InputSize; j++ {
			sum += row[j] * input[j]
		}
		hidden[h] = float32(math.Tanh(float64(sum)))
	}
	for o := 0; o < OutputSize; o++ {
		sum := b2[o]
		row := w2[o*HiddenSize : (o+1)*HiddenSize]
		for h := 0; h < HiddenSize; h++ {
			sum += row[h] * hidden[h]
		}
		output[o] = float32(math.Tanh(float64(sum)))
	}
}

func (e *Engine) mutateChild(target, parent int, collect bool) []WeightChange {
	rate := e.cfg.MutationRate
	if rate <= 0 {
		return nil
	}
	count := int(float64(WeightCount) * rate)
	if count < 1 {
		count = 1
	}
	if count > 32 {
		count = 32
	}
	r := newRNG(uint64(e.generation+1)*0x9e3779b97f4a7c15 ^ uint64(target+1)*0xbf58476d1ce4e5b9 ^ uint64(parent+1))
	base := target * WeightCount
	var changed map[int]float32
	if collect {
		changed = make(map[int]float32, count)
	}
	for i := 0; i < count; i++ {
		idx := int(r.next() % WeightCount)
		delta := (r.float32()*2 - 1) * float32(e.cfg.MutationStrength)
		e.weights[base+idx] = float32(math.Max(-2, math.Min(2, float64(e.weights[base+idx]+delta))))
		if collect {
			changed[idx] = e.weights[base+idx]
		}
	}
	if !collect {
		return nil
	}
	indexes := make([]int, 0, len(changed))
	for idx := range changed {
		indexes = append(indexes, idx)
	}
	sort.Ints(indexes)
	changes := make([]WeightChange, 0, len(indexes))
	for _, idx := range indexes {
		changes = append(changes, WeightChange{Index: idx, Value: changed[idx]})
	}
	return changes
}

func (e *Engine) neighborID(id, dir int) (int, bool) {
	x, y := id%e.cfg.Width, id/e.cfg.Width
	// Clockwise from north-west.
	var dxs = [8]int{-1, 0, 1, 1, 1, 0, -1, -1}
	var dys = [8]int{-1, -1, -1, 0, 1, 1, 1, 0}
	nx, ny := x+dxs[dir], y+dys[dir]
	if nx < 0 || ny < 0 || nx >= e.cfg.Width || ny >= e.cfg.Height {
		return 0, false
	}
	return ny*e.cfg.Width + nx, true
}

func (e *Engine) Status() Status {
	e.mu.RLock()
	defer e.mu.RUnlock()
	backend := "CPU"
	if e.gpuReady {
		backend = "CUDA"
	}
	lastMS := float64(e.lastStep.Microseconds()) / 1000
	actual := e.actualTPS
	return Status{Running: e.running, Generation: e.generation, Width: e.cfg.Width, Height: e.cfg.Height,
		Cells: len(e.states), Alive: e.alive, Workers: e.cfg.Workers, TargetTPS: e.cfg.TargetTPS,
		LastStepMS: lastMS, ActualTPS: actual, ModelBytes: CellModelBytes(),
		TotalModelBytes: uint64(len(e.weights)) * 4, MutationRate: e.cfg.MutationRate,
		MutationStrength: e.cfg.MutationStrength, SurvivalThreshold: e.cfg.SurvivalThreshold,
		BirthThreshold: e.cfg.BirthThreshold, EnergyDrain: e.cfg.EnergyDrain, EnergyRecovery: e.cfg.EnergyRecovery,
		Backend: backend, GPUDevice: e.gpuDevice, GPUPrecision: e.gpuPrecision, GPUReason: e.gpuReason}
}

func (e *Engine) Config() Config { e.mu.RLock(); defer e.mu.RUnlock(); return e.cfg }

func (e *Engine) initializeGPU() error {
	if e.gpu == nil {
		return errors.New("GPU worker is not configured")
	}
	if err := e.gpu.Initialize(e.weights); err != nil {
		return err
	}
	health, err := e.gpu.Health()
	if err != nil {
		return err
	}
	e.gpuReady = true
	e.gpuReason = ""
	if v, ok := health["device"].(string); ok {
		e.gpuDevice = v
	}
	if v, ok := health["precision"].(string); ok {
		e.gpuPrecision = v
	}
	return nil
}

func (e *Engine) tryReconnectGPU() {
	e.mu.RLock()
	shouldTry := e.gpu != nil && !e.gpuReady && e.cfg.BackendMode != "cpu" && !time.Now().Before(e.gpuRetryAt)
	e.mu.RUnlock()
	if !shouldTry {
		return
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.gpu == nil || e.gpuReady || e.cfg.BackendMode == "cpu" || time.Now().Before(e.gpuRetryAt) {
		return
	}
	if err := e.initializeGPU(); err != nil {
		e.gpuReason = err.Error()
		e.gpuRetryAt = time.Now().Add(10 * time.Second)
	}
}

func (e *Engine) UpdateLiveConfig(c Config) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	next := e.cfg
	next.TargetTPS = c.TargetTPS
	next.Workers = c.Workers
	next.MutationRate = c.MutationRate
	next.MutationStrength = c.MutationStrength
	next.SurvivalThreshold = c.SurvivalThreshold
	next.BirthThreshold = c.BirthThreshold
	next.EnergyDrain = c.EnergyDrain
	next.EnergyRecovery = c.EnergyRecovery
	if err := validateConfig(next, e.maxCells); err != nil {
		return err
	}
	e.cfg = next
	e.signalWake()
	return nil
}

func (e *Engine) Reset(cfg Config) error {
	e.Pause()
	e.mu.Lock()
	cfg = normalizeConfig(cfg)
	if err := validateConfig(cfg, e.maxCells); err != nil {
		e.mu.Unlock()
		return err
	}
	err := e.allocateAndSeed(cfg)
	if err != nil {
		e.mu.Unlock()
		return err
	}
	if cfg.BackendMode == "cpu" {
		e.gpuReady = false
		e.gpuReason = ""
	} else if e.gpu != nil {
		if err := e.initializeGPU(); err != nil {
			e.gpuReady = false
			e.gpuReason = err.Error()
			e.gpuRetryAt = time.Now().Add(10 * time.Second)
			if cfg.BackendMode == "gpu" {
				e.mu.Unlock()
				return err
			}
		}
	}
	e.mu.Unlock()
	return nil
}

func (e *Engine) Cell(id int) (CellInfo, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if id < 0 || id >= len(e.states) {
		return CellInfo{}, ErrCellOutOfRange
	}
	s := e.states[id]
	w := e.weights[id*WeightCount : (id+1)*WeightCount]
	var absSum float64
	minW, maxW := float32(math.MaxFloat32), float32(-math.MaxFloat32)
	for _, v := range w {
		absSum += math.Abs(float64(v))
		if v < minW {
			minW = v
		}
		if v > maxW {
			maxW = v
		}
	}
	first := 64
	if len(w) < first {
		first = len(w)
	}
	return CellInfo{ID: id, X: id % e.cfg.Width, Y: id / e.cfg.Width, Alive: s.Alive, Energy: s.Energy, Age: s.Age,
		Memory: append([]float32(nil), s.Memory[:]...), WeightCount: len(w), MeanAbsWeight: absSum / float64(len(w)),
		MinWeight: minW, MaxWeight: maxW, FirstWeights: append([]float32(nil), w[:first]...)}, nil
}

// Frame is a compact binary snapshot: NLF1 + generation(uint64 LE) + width(uint32 LE) + height(uint32 LE) + 2 bytes/cell.
func (e *Engine) Frame() []byte {
	e.mu.RLock()
	defer e.mu.RUnlock()
	buf := make([]byte, 20+len(e.states)*2)
	copy(buf[:4], []byte("NLF1"))
	putU64(buf[4:12], e.generation)
	putU32(buf[12:16], uint32(e.cfg.Width))
	putU32(buf[16:20], uint32(e.cfg.Height))
	for i, s := range e.states {
		if s.Alive {
			buf[20+i*2] = 1
		}
		energy := clamp01(s.Energy)
		buf[21+i*2] = byte(energy * 255)
	}
	return buf
}

func clamp01(v float32) float32 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}
func min32(a, b float32) float32 {
	if a < b {
		return a
	}
	return b
}
func putU32(b []byte, v uint32) {
	b[0] = byte(v)
	b[1] = byte(v >> 8)
	b[2] = byte(v >> 16)
	b[3] = byte(v >> 24)
}
func putU64(b []byte, v uint64) {
	for i := 0; i < 8; i++ {
		b[i] = byte(v >> (8 * i))
	}
}

type rng struct{ x uint64 }

func newRNG(seed uint64) rng {
	if seed == 0 {
		seed = 0x6a09e667f3bcc909
	}
	return rng{x: seed}
}
func (r *rng) next() uint64 {
	r.x += 0x9e3779b97f4a7c15
	z := r.x
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}
func (r *rng) float32() float32 { return float32(r.next()>>40) / float32(1<<24) }

func initNetwork(w []float32, r *rng) {
	w1n := HiddenSize * InputSize
	b1n := HiddenSize
	w2Start := w1n + b1n
	s1 := float32(math.Sqrt(6.0 / float64(InputSize+HiddenSize)))
	s2 := float32(math.Sqrt(6.0 / float64(HiddenSize+OutputSize)))
	for i := 0; i < w1n; i++ {
		w[i] = (r.float32()*2 - 1) * s1
	}
	for i := 0; i < b1n; i++ {
		w[w1n+i] = (r.float32()*2 - 1) * 0.02
	}
	for i := 0; i < OutputSize*HiddenSize; i++ {
		w[w2Start+i] = (r.float32()*2 - 1) * s2
	}
	for i := w2Start + OutputSize*HiddenSize; i < len(w); i++ {
		w[i] = (r.float32()*2 - 1) * 0.02
	}
}
