# Physics-Informed Neural Network (PINN) as a Virtual Temperature Sensor

A physics-informed neural network built from scratch in **Python and PyTorch**. It predicts the cool-down of an electric motor and identifies an unknown physical parameter from only a short window of noisy sensor data.

## Key results

| Result | Value |
|---|---|
| Prediction horizon | 60 min from only 15 min of noisy sensor data (25 %) |
| Max. prediction error (PINN) | 0.21 °C |
| Max. prediction error (conventional neural network) | 34.5 °C |
| Error reduction vs. conventional network | 99 % |
| Identified cooling constant k (true value 0.1 1/min) | 0.1010 1/min (1 % deviation) |
| Data reduction (10 → 1 sensor point) | error still < 1 °C |

![PINN vs conventional neural network](figures/forward_pinn_vs_nn.png)

## The problem

After shutdown, a motor cools according to **Newton's law of cooling**:

```
dT/dt = -k · (T - T_env),    T(0) = T0
```

Real sensors only give data for a short time, and parameters such as the cooling constant `k` are often unknown. A conventional neural network fits the measured data but fails outside it; it predicted temperatures below 0 °C. A PINN adds the physics law to the training loss, so its predictions stay physically consistent where there is no data.

## Method

- **Network:** fully connected, 1 → 32 → 32 → 1, tanh activation
- **Loss:** `λ · data loss + physics loss`, where the physics loss is the mean squared residual of the cooling equation at 60 collocation points from 0 to 60 min
- **Derivatives:** dT/dt computed with PyTorch `autograd`
- **Inverse problem:** `k` is a trainable parameter (`torch.nn.Parameter`) optimised together with the network weights
- **Optimiser:** Adam, learning rate 0.001

![Identification of k during training](figures/k_identification.png)

## Notebooks

| Notebook | Content |
|---|---|
| `01_Baseline_Neural_Network.ipynb` | Conventional neural network and its extrapolation failure |
| `02_Forward_PINN_and_Sensitivity_Studies.ipynb` | Forward PINN, comparison with the baseline, four sensitivity studies |
| `03_Inverse_Problem_Parameter_Identification.ipynb` | Identification of the unknown cooling constant, robustness study |

The full project report is in `PINN_Project_Report_Kishore_Ramakrishnan.pdf`.

## Sensitivity studies

- **Physics domain:** predictions are only reliable where collocation points enforce the physics.
- **Data amount:** with k known, even 1 sensor point gives < 1 °C error.
- **Loss weighting:** without balancing, the network overfits sensor noise (error 0.21 → 0.87 °C).
- **Wrong physical parameter:** a wrong k makes the PINN confidently wrong; this motivates the inverse problem.

![Robustness to different starting values](figures/robustness_start_values.png)

## Limitations

This is a verified proof of concept on synthetic data. Newton's law of cooling has a closed-form solution, so a classical curve fit can also find k. The same PINN workflow applies to partial differential equations (e.g. heat conduction in complex geometries) where no closed-form solution exists.

## How to run

Open any notebook in [Google Colab](https://colab.research.google.com) via *File → Upload notebook*, then run the cells from top to bottom. No installation is needed.

Requirements for running locally: Python 3, PyTorch, NumPy, Matplotlib.

## Author

**Kishore Ramakrishnan**, M.Sc. student in Mechanical Engineering and Mechatronics, Kaiserslautern University of Applied Sciences
[LinkedIn](https://www.linkedin.com/in/kishore-ramakrishnan-1b5628354/)
