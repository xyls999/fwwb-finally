# Stage 1A: scan-based locomotion teacher

This stage trains the low-level policy on slopes and stairs only. It does not
train maze completion, wall avoidance, or goal navigation. The policy contract
is:

- actor observation: `proprio(45) + height_scan(256) = 301`
- height scan: `16 x 16`, slice `obs[45:301]`
- action: 12 Go2 joint actions
- command curriculum: `0.12..0.55 m/s` initially, up to `1.40 m/s`
- terrain: `pyramid_slope`, `pyramid_slope_inv`, `pyramid_stairs`,
  `pyramid_stairs_inv`
- maze proportion: `0`

## Start

The repository currently selects Stage 1A through
`conf/training_stage.txt`. The file contains `loco_pretrain`, so a normal
platform start uses the correct stage without relying on an inherited shell
environment variable. For a direct terminal run, the environment variable
has higher priority:

```bash
export KAIWU_TRAIN_STAGE=loco_pretrain
python3 train_test.py
```

On PowerShell:

```powershell
$env:KAIWU_TRAIN_STAGE = "loco_pretrain"
python train_test.py
```

The default stage remains `TrackLBCLocoConfig`; leaving the variable unset
does not switch a package that has no `conf/training_stage.txt` back to
Standard. After Stage 1A produces a stable teacher, change
`conf/training_stage.txt` to `track_lbc_loco` and set
`preload_model=true` in `conf/configure_app.toml` before the next Track phase:

```bash
printf 'track_lbc_loco\n' > conf/training_stage.txt
```

The checkpoint prefix is `model.ckpt-locomotion-<id>.pkl`, which is compatible
with the platform model-directory probe.
