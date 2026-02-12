


# Multi-Agent Path Planning with Curriculum Learning

A reinforcement learning-based multi-agent path planning system using Soft Actor-Critic (SAC) with curriculum learning and attention mechanisms.

## 📋 Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage](#usage)
  - [Basic SAC Training](#basic-sac-training)
  - [Curriculum Learning](#curriculum-learning)
  - [Baseline Methods](#baseline-methods)
- [Configuration](#configuration)
- [Results](#results)
- [Citation](#citation)

## ✨ Features

- **Multi-Agent Coordination**: Leader-follower formation control with dynamic agent count adaptation
- **Curriculum Learning**: Progressive task difficulty with automatic knowledge transfer
- **Attention Mechanism**: Structured attention networks for agent communication
- **Multiple Algorithms**:
  - SAC (Soft Actor-Critic)
  - MASAC (Multi-Agent SAC with attention)
  - H-CRRT (Hierarchical RRT* baseline)
- **Flexible Environment**: Customizable obstacles, goals, and agent configurations
- **Visualization**: Real-time rendering and trajectory analysis

## 📁 Project Structure

```
path planning2/
├── main_SAC.py                    # Basic SAC implementation
├── main_SAC_curriculum.py         # Curriculum learning with MASAC
├── requirements.txt               # Python dependencies
│
├── rl_env/                        # Reinforcement learning environment
│   ├── path_env.py               # Main environment interface
│   └── components/               # Entity management, rewards, rendering
│
├── masac_adapter/                # Multi-agent SAC with attention
│   ├── actor_networks.py         # Leader and follower actor networks
│   ├── critic_networks.py        # Structured attention critic
│   ├── smer_memory.py            # Experience replay buffer
│   └── masac_controller.py       # MASAC controller
│
├── curriculum/                    # Curriculum learning framework
│   ├── curriculum_manager.py     # Task progression manager
│   ├── task_generator.py         # Task difficulty generator
│   ├── task_sequencer.py         # Task ordering
│   └── knowledge_transfer.py     # Policy transfer between tasks
│
├── H_CRRT/                       # Baseline RRT* planner
│   ├── rrtstar.py               # RRT* path planning
│   ├── formation.py             # Formation control
│   └── tracking.py              # Path tracking controller
│
└── masac_no_curriculum/          # Ablation study versions
    └── masac_no_attention/

```

## 🔧 Installation

### Prerequisites

- Python 3.7+
- CUDA-capable GPU (recommended for training)

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Key Dependencies

- PyTorch >= 1.8.0
- NumPy
- Pygame (for visualization)
- Matplotlib (for plotting)
- TensorBoard (for training logs)

## 🚀 Quick Start

### 1. Basic Training

Train a basic SAC agent:

```bash
python main_SAC.py --mode train
```

### 2. Curriculum Learning Training

Train with progressive curriculum:

```bash
python main_SAC_curriculum.py --use_curriculum
```

### 3. Test Trained Model

```bash
python main_SAC_curriculum.py --test --model_path Path_SAC_curriculum_step4_ep80
```

## 📖 Usage

### Basic SAC Training

#### Train without rendering

```bash
python main_SAC.py --mode train
```

#### Train with visualization

```bash
python main_SAC.py --mode train --render
```

#### Test trained model

```bash
python main_SAC.py --mode test
```

#### Test with custom model path

```bash
python main_SAC.py --mode test --model_path D:/pa/path planning2/Path_SAC_actor_L1.pth
```

### Curriculum Learning

#### Train with curriculum

```bash
python main_SAC_curriculum.py --use_curriculum
```

#### Train with visualization

```bash
python main_SAC_curriculum.py --use_curriculum --render
```

#### Test mode

```bash
python main_SAC_curriculum.py --test
```

#### Adjust logging level

```bash
python main_SAC_curriculum.py --log_level warning
```

#### Test with custom configuration

```bash
python main_SAC_curriculum.py --test \
    --model_path D:/pa/path planning2/Path_SAC_curriculum_step4_ep80 \
    --test_episodes 100 \
    --hero_count 1 \
    --enemy_count 3 \
    --obstacle_count 2
```

### Available Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--mode` | str | train | Mode: `train` or `test` |
| `--render` | flag | False | Enable visualization |
| `--use_curriculum` | flag | False | Enable curriculum learning |
| `--test` | flag | False | Run in test mode |
| `--test_episodes` | int | 100 | Number of test episodes |
| `--hero_count` | int | 1 | Number of leader agents |
| `--enemy_count` | int | 4 | Number of follower agents |
| `--obstacle_count` | int | 1 | Number of obstacles |
| `--model_path` | str | - | Path to saved model |
| `--log_level` | str | info | Logging level: `debug`, `info`, `warning`, `error` |
| `--test_speed` | float | 1.0 | Test simulation speed |
| `--analyze` | flag | False | Generate analysis plots |
| `--result_path` | str | results/ | Path to save results |

### Baseline Methods

#### Run H-CRRT baseline

```bash
cd H_CRRT
python run_hcrrt.py --hero_count 1 --enemy_count 3 --obstacle_count 3 --test_episodes 20
```

## ⚙️ Configuration

### Environment Parameters

Edit configuration in `rl_env/components/entities.py`:

```python
SCREEN_W = 800          # Environment width
SCREEN_H = 600          # Environment height
AREA_X = 100           # Valid area boundaries
AREA_Y = 100
AREA_WITH = 600
AREA_HEIGHT = 500
```

### Curriculum Settings

Modify curriculum parameters in `curriculum/utils/config.py`:

```python
curriculum_manager:
  max_curriculum_steps: 20
  max_episodes_per_task: 200
  evaluation_window: 15
  success_rate_threshold: 0.9
```

### Training Hyperparameters

Adjust in `main_SAC_curriculum.py`:

```python
batch_size = 256
gamma = 0.99
tau = 0.01
value_lr = 3e-4
policy_lr = 1e-4
```

## 📊 Results

Training results are saved in:
- `results/`: Test results and analysis
- `models/`: Saved model checkpoints
- TensorBoard logs for training curves

### Visualize Training

```bash
tensorboard --logdir=runs
```

## 🎯 Key Algorithms

### 1. MASAC (Multi-Agent SAC)

- Role-specific actor networks (leader/follower)
- Structured attention critic for agent coordination
- Shared replay buffer with experience prioritization

### 2. Curriculum Learning

- Fixed task progression with increasing difficulty
- Knowledge transfer via policy parameter reuse
- Adaptive agent count scaling

### 3. H-CRRT Baseline

- Hierarchical RRT* for global path planning
- Distributed formation tracking control
- Pure pursuit and speed synchronization

## 📝 Notes

- First training run will be slower due to environment initialization
- GPU is highly recommended for training (10-100x speedup)
- Rendering significantly slows down training
- Saved models include both actor and critic networks

## 🐛 Troubleshooting

### CUDA Out of Memory

Reduce batch size or replay buffer size:
```bash
python main_SAC_curriculum.py --batch_size 128
```

### Pygame Display Issues

Run without rendering:
```bash
python main_SAC_curriculum.py --use_curriculum
```

### Slow Training

- Disable rendering during training
- Reduce number of training episodes
- Use GPU acceleration

## 📄 License

This project is available for academic and research purposes.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## 📧 Contact

For questions or collaboration, please open an issue on GitHub.

---

**Last Updated**: February 2026


