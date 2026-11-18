package engine

import (
	"bufio"
	"compress/gzip"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"time"

	"neural-life/internal/rules"
)

const checkpointVersion uint16 = 4
const stateRecordBytesV1 = 1 + 4 + 4 + 16*4
const stateRecordBytes = 1 + 1 + 4 + 4 + 4 + 16*4
const stateRecordBytesV3 = 1 + 1 + 4 + 4 + 16*4

type checkpointHeader struct {
	Version     uint16    `json:"version"`
	InputSize   int       `json:"inputSize"`
	HiddenSize  int       `json:"hiddenSize"`
	OutputSize  int       `json:"outputSize"`
	WeightCount int       `json:"weightCount"`
	Config      Config    `json:"config"`
	Generation  uint64    `json:"generation"`
	Births      [8]uint64 `json:"births,omitempty"`
	Deaths      [8]uint64 `json:"deaths,omitempty"`
	Eaten       [8]uint64 `json:"eaten,omitempty"`
}

func SafeCheckpointName(name string) (string, error) {
	name = strings.TrimSpace(name)
	if name == "" {
		return "", errors.New("checkpoint name is required")
	}
	if len(name) > 64 {
		return "", errors.New("checkpoint name must be at most 64 characters")
	}
	for _, r := range name {
		if !(r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || r == '-' || r == '_' || r == '.') {
			return "", errors.New("checkpoint name may contain only letters, digits, dot, dash and underscore")
		}
	}
	if name == "." || name == ".." {
		return "", errors.New("invalid checkpoint name")
	}
	return name, nil
}

func (e *Engine) SaveCheckpoint(dir, name string) (string, error) {
	e.checkpointMu.Lock()
	defer e.checkpointMu.Unlock()
	e.Pause()
	safe, err := SafeCheckpointName(name)
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(dir, 0o750); err != nil {
		return "", fmt.Errorf("create checkpoint directory: %w", err)
	}
	path := filepath.Join(dir, safe+".nlc")
	tmp := path + ".tmp"
	f, err := os.OpenFile(tmp, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, 0o640)
	if err != nil {
		return "", fmt.Errorf("create checkpoint: %w", err)
	}
	ok := false
	defer func() {
		_ = f.Close()
		if !ok {
			_ = os.Remove(tmp)
		}
	}()

	e.mu.RLock()
	header := checkpointHeader{Version: checkpointVersion, InputSize: InputSize, HiddenSize: HiddenSize, OutputSize: OutputSize, WeightCount: WeightCount, Config: e.cfg, Generation: e.generation, Births: e.births, Deaths: e.deaths, Eaten: e.eaten}
	states := e.states
	weights := e.weights
	meta, err := json.Marshal(header)
	if err != nil {
		e.mu.RUnlock()
		return "", err
	}
	if len(meta) > 1<<20 {
		e.mu.RUnlock()
		return "", errors.New("checkpoint metadata too large")
	}
	if _, err = f.Write([]byte("NLCK")); err == nil {
		var b [6]byte
		binary.LittleEndian.PutUint16(b[:2], checkpointVersion)
		binary.LittleEndian.PutUint32(b[2:], uint32(len(meta)))
		_, err = f.Write(b[:])
	}
	if err == nil {
		_, err = f.Write(meta)
	}
	if err != nil {
		e.mu.RUnlock()
		return "", fmt.Errorf("write checkpoint header: %w", err)
	}
	gz := gzip.NewWriter(f)
	bw := bufio.NewWriterSize(gz, 1<<20)
	buf := make([]byte, 1<<20)
	used := 0
	flush := func() error {
		if used == 0 {
			return nil
		}
		_, er := bw.Write(buf[:used])
		used = 0
		return er
	}
	for _, s := range states {
		if used+stateRecordBytes > len(buf) {
			if err = flush(); err != nil {
				break
			}
		}
		buf[used] = 0
		if s.Alive {
			buf[used] = 1
		}
		buf[used+1] = s.Species
		binary.LittleEndian.PutUint32(buf[used+2:], math.Float32bits(s.Energy))
		binary.LittleEndian.PutUint32(buf[used+6:], math.Float32bits(s.Stamina))
		binary.LittleEndian.PutUint32(buf[used+10:], s.Age)
		p := used + 14
		for _, v := range s.Memory {
			binary.LittleEndian.PutUint32(buf[p:], math.Float32bits(v))
			p += 4
		}
		used += stateRecordBytes
	}
	if err == nil {
		err = flush()
	}
	// Store the dense per-cell neural parameters as little-endian float32 values.
	const floatsPerChunk = (1 << 20) / 4
	for off := 0; err == nil && off < len(weights); off += floatsPerChunk {
		end := off + floatsPerChunk
		if end > len(weights) {
			end = len(weights)
		}
		b := make([]byte, (end-off)*4)
		for i, v := range weights[off:end] {
			binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(v))
		}
		_, err = bw.Write(b)
	}
	if err == nil {
		err = bw.Flush()
	}
	if closeErr := gz.Close(); err == nil {
		err = closeErr
	}
	e.mu.RUnlock()
	if err != nil {
		return "", fmt.Errorf("write checkpoint payload: %w", err)
	}
	if err = f.Sync(); err != nil {
		return "", fmt.Errorf("sync checkpoint: %w", err)
	}
	if err = f.Close(); err != nil {
		return "", fmt.Errorf("close checkpoint: %w", err)
	}
	if err = os.Rename(tmp, path); err != nil {
		return "", fmt.Errorf("commit checkpoint: %w", err)
	}
	if d, openErr := os.Open(dir); openErr == nil {
		_ = d.Sync()
		_ = d.Close()
	}
	ok = true
	return path, nil
}

// normalizeCheckpointConfig supplies defaults for fields added after the v0.1
// checkpoint format. It checks key presence, not zero values, so a user can
// intentionally persist settings such as mutationStrength=0 or energyDrain=0.
func normalizeCheckpointConfig(meta []byte, cfg Config) Config {
	// Check actual nested Config keys so intentional zero values survive restore.
	var root map[string]json.RawMessage
	var configRaw map[string]json.RawMessage
	if json.Unmarshal(meta, &root) == nil {
		if raw, ok := root["config"]; ok {
			_ = json.Unmarshal(raw, &configRaw)
		}
	}
	if configRaw == nil {
		configRaw = root
	}
	if _, ok := configRaw["mutationStrength"]; !ok {
		cfg.MutationStrength = 0.12
	}
	if _, ok := configRaw["survivalThreshold"]; !ok {
		cfg.SurvivalThreshold = -0.88
	}
	if _, ok := configRaw["birthThreshold"]; !ok {
		cfg.BirthThreshold = 0.65
	}
	if _, ok := configRaw["energyDrain"]; !ok {
		cfg.EnergyDrain = 0.0015
	}
	if _, ok := configRaw["energyRecovery"]; !ok {
		cfg.EnergyRecovery = 0.00015
	}

	// Fill fields absent from pre-v0.4 species records while preserving explicit zero values.
	if rawSpecies, ok := configRaw["species"]; ok {
		var records []map[string]json.RawMessage
		if json.Unmarshal(rawSpecies, &records) == nil {
			defaults := DefaultSpecies()
			for i := range cfg.Species {
				var rec map[string]json.RawMessage
				if i < len(records) {
					rec = records[i]
				} else {
					rec = map[string]json.RawMessage{}
				}
				for _, d := range defaults {
					if d.ID != cfg.Species[i].ID {
						continue
					}
					if _, ok := rec["maxEnergy"]; !ok {
						cfg.Species[i].MaxEnergy = d.MaxEnergy
					}
					if _, ok := rec["stamina"]; !ok {
						cfg.Species[i].Stamina = d.Stamina
					}
					if _, ok := rec["reproductionCost"]; !ok {
						cfg.Species[i].ReproductionCost = d.ReproductionCost
					}
					if _, ok := rec["mutationRate"]; !ok {
						cfg.Species[i].MutationRate = d.MutationRate
					}
					if _, ok := rec["mutationStrength"]; !ok {
						cfg.Species[i].MutationStrength = d.MutationStrength
					}
					if _, ok := rec["energyDrain"]; !ok {
						cfg.Species[i].EnergyDrain = d.EnergyDrain
					}
					if _, ok := rec["energyRecovery"]; !ok {
						cfg.Species[i].EnergyRecovery = d.EnergyRecovery
					}
					if _, ok := rec["huntGain"]; !ok {
						cfg.Species[i].HuntGain = cfg.Species[i].EnergyGain
						if cfg.Species[i].HuntGain == 0 {
							cfg.Species[i].HuntGain = d.HuntGain
						}
					}
					if _, ok := rec["huntDamage"]; !ok {
						cfg.Species[i].HuntDamage = d.HuntDamage
					}
					if _, ok := rec["protection"]; !ok {
						cfg.Species[i].Protection = d.Protection
					}
					if _, ok := rec["maxPopulationPercent"]; !ok {
						cfg.Species[i].MaxPopulationPercent = d.MaxPopulationPercent
					}
					if _, ok := rec["staminaDrain"]; !ok {
						cfg.Species[i].StaminaDrain = d.StaminaDrain
					}
					if _, ok := rec["staminaRecovery"]; !ok {
						cfg.Species[i].StaminaRecovery = d.StaminaRecovery
					}
					if _, ok := rec["huntStaminaCost"]; !ok {
						cfg.Species[i].HuntStaminaCost = d.HuntStaminaCost
					}
					if _, ok := rec["reproductionStaminaCost"]; !ok {
						cfg.Species[i].ReproductionStaminaCost = d.ReproductionStaminaCost
					}
					break
				}
			}
		}
	}
	return normalizeConfig(cfg)
}

func (e *Engine) LoadCheckpoint(dir, name string) error {
	e.checkpointMu.Lock()
	defer e.checkpointMu.Unlock()
	e.Pause()
	safe, err := SafeCheckpointName(name)
	if err != nil {
		return err
	}
	path := filepath.Join(dir, safe+".nlc")
	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("open checkpoint: %w", err)
	}
	defer f.Close()
	fixed := make([]byte, 10)
	if _, err = io.ReadFull(f, fixed); err != nil {
		return fmt.Errorf("read checkpoint header: %w", err)
	}
	if string(fixed[:4]) != "NLCK" {
		return errors.New("not a Neural Life checkpoint")
	}
	version := binary.LittleEndian.Uint16(fixed[4:6])
	if version != 1 && version != 2 && version != 3 && version != checkpointVersion {
		return fmt.Errorf("unsupported checkpoint version %d", version)
	}
	metaLen := binary.LittleEndian.Uint32(fixed[6:10])
	if metaLen == 0 || metaLen > 1<<20 {
		return errors.New("invalid checkpoint metadata length")
	}
	meta := make([]byte, metaLen)
	if _, err = io.ReadFull(f, meta); err != nil {
		return fmt.Errorf("read checkpoint metadata: %w", err)
	}
	var h checkpointHeader
	if err = json.Unmarshal(meta, &h); err != nil {
		return fmt.Errorf("decode checkpoint metadata: %w", err)
	}
	if h.Version != version {
		return fmt.Errorf("metadata version %d does not match", h.Version)
	}
	if h.InputSize != InputSize || h.HiddenSize != HiddenSize || h.OutputSize != OutputSize || h.WeightCount != WeightCount {
		return fmt.Errorf("checkpoint neural architecture %dx%dx%d (%d weights) is incompatible with this binary", h.InputSize, h.HiddenSize, h.OutputSize, h.WeightCount)
	}
	cfg := normalizeCheckpointConfig(meta, h.Config)
	ruleProgram := rules.Program{}
	if cfg.RuleEnabled && cfg.ActiveRuleCode != "" {
		compiled, compileErr := rules.Compile(cfg.ActiveRuleCode)
		if compileErr != nil {
			return fmt.Errorf("compile checkpoint interaction rule: %w", compileErr)
		}
		ruleProgram = compiled
	}
	// Backend selection, GPU endpoint and checkpoint path belong to the running
	// deployment, not to a portable simulation snapshot. Keep the current
	// process settings when loading a checkpoint created on another host.
	e.mu.RLock()
	runtimeConfig := e.cfg
	e.mu.RUnlock()
	cfg.BackendMode = runtimeConfig.BackendMode
	cfg.GPUURL = runtimeConfig.GPUURL
	cfg.CheckpointDir = runtimeConfig.CheckpointDir
	if err = validateConfig(cfg, e.maxCells); err != nil {
		return fmt.Errorf("checkpoint grid rejected: %w", err)
	}
	gz, err := gzip.NewReader(f)
	if err != nil {
		return fmt.Errorf("open compressed payload: %w", err)
	}
	br := bufio.NewReaderSize(gz, 1<<20)
	n := cfg.Width * cfg.Height
	states := make([]CellState, n)
	recordBytes := stateRecordBytes
	if version == 1 {
		recordBytes = stateRecordBytesV1
	} else if version < 4 {
		recordBytes = stateRecordBytesV3
	}
	record := make([]byte, recordBytes)
	alive := 0
	for i := 0; i < n; i++ {
		if _, err = io.ReadFull(br, record); err != nil {
			_ = gz.Close()
			return fmt.Errorf("read cell state %d: %w", i, err)
		}
		species, energyOff, staminaOff, ageOff, memoryOff := uint8(0), 1, -1, 5, 9
		if version >= 2 {
			species = record[1]
			energyOff, ageOff, memoryOff = 2, 6, 10
		}
		if version >= 4 {
			staminaOff, ageOff, memoryOff = 6, 10, 14
		}
		stamina := speciesByID(cfg, species).Stamina
		if staminaOff >= 0 {
			stamina = math.Float32frombits(binary.LittleEndian.Uint32(record[staminaOff : staminaOff+4]))
		}
		s := CellState{Alive: record[0] != 0, Species: species, Energy: math.Float32frombits(binary.LittleEndian.Uint32(record[energyOff : energyOff+4])), Stamina: stamina, Age: binary.LittleEndian.Uint32(record[ageOff : ageOff+4])}
		p := memoryOff
		for j := 0; j < 16; j++ {
			s.Memory[j] = math.Float32frombits(binary.LittleEndian.Uint32(record[p : p+4]))
			p += 4
		}
		states[i] = s
		if s.Alive {
			alive++
		}
	}
	weights := make([]float32, n*WeightCount)
	const floatsPerChunk = (1 << 18)
	for off := 0; off < len(weights); off += floatsPerChunk {
		end := off + floatsPerChunk
		if end > len(weights) {
			end = len(weights)
		}
		b := make([]byte, (end-off)*4)
		if _, err = io.ReadFull(br, b); err != nil {
			_ = gz.Close()
			return fmt.Errorf("read network weights at %d: %w", off, err)
		}
		for i := range weights[off:end] {
			weights[off+i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
		}
	}
	if err = gz.Close(); err != nil {
		return fmt.Errorf("finish checkpoint decompression: %w", err)
	}

	e.mu.Lock()
	e.cfg = cfg
	e.speciesTable = makeSpeciesTable(cfg)
	e.ruleProgram = ruleProgram
	e.states = states
	e.nextStates = make([]CellState, n)
	e.weights = weights
	e.birthScore = make([]float32, n)
	e.birthDir = make([]uint8, n)
	e.generation = h.Generation
	e.births = h.Births
	e.deaths = h.Deaths
	e.eaten = h.Eaten
	e.alive = alive
	e.predatorAlive = 0
	e.speciesCounts = [8]int{}
	for _, st := range states {
		if st.Alive {
			if int(st.Species) < len(e.speciesCounts) {
				e.speciesCounts[st.Species]++
			}
			if speciesByID(cfg, st.Species).CanConsume {
				e.predatorAlive++
			}
		}
	}
	e.running = false
	e.lastStep = 0
	e.lastGenerationAt = time.Time{}
	e.actualTPS = 0
	if cfg.BackendMode == "cpu" {
		e.gpuReady = false
		e.gpuReason = ""
	} else if e.gpu != nil {
		if gpuErr := e.initializeGPU(); gpuErr != nil {
			e.gpuReady = false
			e.gpuReason = gpuErr.Error()
			e.gpuRetryAt = time.Now().Add(10 * time.Second)
			if cfg.BackendMode == "gpu" {
				e.mu.Unlock()
				return fmt.Errorf("restore GPU model after checkpoint load: %w", gpuErr)
			}
		}
	}
	e.mu.Unlock()
	return nil
}

func (e *Engine) ListCheckpoints(dir string) ([]map[string]any, error) {
	entries, err := os.ReadDir(dir)
	if errors.Is(err, os.ErrNotExist) {
		return []map[string]any{}, nil
	}
	if err != nil {
		return nil, err
	}
	out := make([]map[string]any, 0)
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".nlc") {
			continue
		}
		info, er := entry.Info()
		if er != nil {
			continue
		}
		out = append(out, map[string]any{"name": strings.TrimSuffix(entry.Name(), ".nlc"), "sizeBytes": info.Size(), "modified": info.ModTime().UTC()})
	}
	return out, nil
}
