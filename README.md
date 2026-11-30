# Raha — AI-Powered Ergonomic Workstation Digital Twin

<p align="center">
  <strong>Adapt the workstation. Protect the person.</strong><br/>
  An AI-powered digital twin prototype designed to help reduce ergonomic risks and musculoskeletal disorders (TMS/MSDs) in industrial workstations.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/AI-Machine%20Learning-blue" />
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/HTML5-E34F26?logo=html5&logoColor=white" />
  <img src="https://img.shields.io/badge/3D-Three.js-black" />
  <img src="https://img.shields.io/badge/Status-Prototype-success" />
</p>

## Overview

**Raha** is an intelligent ergonomic workstation solution developed to help occupational-health professionals evaluate working postures and optimize industrial workstation configurations.

By combining biomechanical calculations, machine learning, and 3D visualization, Raha creates a digital representation of a worker and their workstation.

Its main philosophy:

**Adapt the workstation to the person — never the person to the workstation.**

Developed by **Team Fekra 3tayer** for SSTHack · Poste 1.5 (MARTEK).

## Key Features

- **3D Digital Twin:** Visualize the worker and industrial workstation.
- **AI Risk Assessment:** Estimate ergonomic risk by body region.
- **Biomechanical Engine:** Calculate upper-body joint angles and RULA-inspired scores.
- **Machine Learning:** Use Random Forest models for posture and risk estimation.
- **Smart Optimization:** Identify workstation dimensions that respect medical constraints.
- **Position Prediction:** Recommend adapted workstation configurations.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | AI and biomechanical calculations |
| Scikit-learn | Machine learning |
| HTML / JavaScript | Application interface |
| Three.js | 3D visualization |
| Blender | 3D model creation |
| Pandas / NumPy | Data processing |

## Project Structure

```text
Raha/
├── app/
│   ├── raha_medecin.html
│   ├── operatrice.glb.js
│   └── atelier.glb.js
├── ia/
│   ├── moteur.py
│   ├── generer_dataset.py
│   ├── entrainer.py
│   ├── optimiser.py
│   ├── predire_position.py
│   ├── generer_positions.py
│   ├── entrainer_position.py
│   ├── modele.joblib
│   ├── modele_position.joblib
│   └── requirements.txt
├── livrables/
└── logo/
```

## Getting Started

### Run the application

Open:

`Raha/app/raha_medecin.html`

Use a recent version of Google Chrome.

### Run the AI models

```bash
cd Raha/ia
pip install -r requirements.txt
```

Generate training data and train the risk model:

```bash
python generer_dataset.py
python entrainer.py
```

Run the optimization example:

```bash
python optimiser.py
```

Generate and train the position model:

```bash
python generer_positions.py
python entrainer_position.py
```

## Documentation

Explore the `livrables/` directory for:

- Solution presentation
- Economic assessment
- Technical architecture
- Field-validation protocol
- Project pitch presentation

## Responsible Use

Raha is a research and demonstration prototype, not a medical device or diagnostic system.

Its calculations are based on simulated postures and synthetic datasets. Real-world deployment requires validation by qualified ergonomics and occupational-health professionals.

The project prioritizes privacy and ethical design: workstation adaptation rather than worker selection.

## Team

**Team Fekra 3tayer**

Developed for SSTHack · Poste 1.5 (MARTEK).

## License

No license has currently been specified. Third-party components remain subject to their respective licenses.
