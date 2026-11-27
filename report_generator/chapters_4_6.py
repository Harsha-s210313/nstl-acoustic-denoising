"""
Chapters 4, 5, and 6 of the Major Project Report.
- Chapter 4: Theoretical and Mathematical Formulation
- Chapter 5: System Requirements and Specifications
- Chapter 6: Design and Detailed Implementation
"""

def get_chapters_4_6():
    return r"""% =============================================================================
% CHAPTER 4: THEORETICAL & MATHEMATICAL FORMULATION
% =============================================================================
\chapter{Theoretical and Mathematical Formulation}
\label{ch:mathematical_formulation}

\section{Acoustic Wave Equation in Fluid Media and the Helmholtz Formulation}
Acoustic wave propagation in an inhomogeneous, non-viscous fluid medium is fundamentally governed by the hydrodynamic conservation of mass (continuity equation), conservation of momentum (Euler's equation of motion), and the thermodynamic equation of state relating pressure perturbations to density fluctuations:
\begin{align}
    \frac{\partial \rho}{\partial t} + \nabla \cdot (\rho \bm{v}) &= 0 \quad \text{(Conservation of Mass)} \label{eq:continuity} \\
    \rho \left( \frac{\partial \bm{v}}{\partial t} + (\bm{v} \cdot \nabla) \bm{v} \right) &= -\nabla p + \bm{F}_{\text{ext}} \quad \text{(Conservation of Momentum)} \label{eq:euler} \\
    p - p_0 &= c^2 (\rho - \rho_0) \quad \text{(Equation of State)} \label{eq:state}
\end{align}
where $\rho(\bm{r}, t) = \rho_0 + \rho'(\bm{r}, t)$ is the total fluid density, $p(\bm{r}, t) = p_0 + p'(\bm{r}, t)$ is the total acoustic pressure, $\bm{v}(\bm{r}, t)$ is the particle velocity vector, and $c$ is the speed of sound.

By linearizing Equations~(\ref{eq:continuity})--(\ref{eq:state}) under small perturbation assumptions ($p' \ll p_0$, $\rho' \ll \rho_0$, $|\bm{v}| \ll c$) and eliminating the particle velocity $\bm{v}$, we obtain the linear inhomogeneous acoustic wave equation in a media with source mass injection rate $q(\bm{r}, t)$:
\begin{equation}
    \nabla^2 p(\bm{r}, t) - \frac{1}{c^2(\bm{r})} \frac{\partial^2 p(\bm{r}, t)}{\partial t^2} = -\rho_0 \frac{\partial q(\bm{r}, t)}{\partial t}
    \label{eq:linear_wave_eq}
\end{equation}
For time-harmonic acoustic fields with angular frequency $\omega = 2\pi f$ where $p(\bm{r}, t) = \text{Re}\{\Psi(\bm{r}) e^{-j\omega t}\}$, Equation~(\ref{eq:linear_wave_eq}) reduces to the spatial inhomogeneous Helmholtz equation:
\begin{equation}
    \nabla^2 \Psi(\bm{r}) + k^2(\bm{r}) \Psi(\bm{r}) = -f(\bm{r})
    \label{eq:helmholtz_eq}
\end{equation}
where $k(\bm{r}) = \frac{\omega}{c(\bm{r})}$ is the spatially varying acoustic wavenumber, and $f(\bm{r})$ represents the spatial acoustic source distribution.

\section{Acoustic Transmission Loss and Environmental Ocean Attenuation}
As an acoustic wave propagates away from a source at range $R$, its acoustic energy spreads geometrically and undergoes volumetric absorption. Transmission Loss ($TL$) in decibels (dB) referenced to $1$~meter is defined as:
\begin{equation}
    TL = 10 \log_{10}\left( \frac{I(1\text{ m})}{I(R)} \right) = 20 \log_{10}\left( \frac{|p(1\text{ m})|}{|p(R)|} \right)
    \label{eq:tl_definition}
\end{equation}
In shallow-water acoustic waveguides bounded by the sea surface and sea bottom, transmission loss transitions from spherical spreading to cylindrical waveguide spreading:
\begin{equation}
    TL = \begin{cases}
        20 \log_{10}(R) + \alpha(f) R \times 10^{-3} & R \le R_{\text{trans}} \quad \text{(Spherical Spreading)} \\
        10 \log_{10}(R_{\text{trans}}) + 10 \log_{10}(R) + \alpha(f) R \times 10^{-3} & R > R_{\text{trans}} \quad \text{(Cylindrical Spreading)}
    \end{cases}
    \label{eq:spreading_models}
\end{equation}
where $R_{\text{trans}}$ is the transition range (proportional to water depth $H$).

The frequency-dependent absorption coefficient $\alpha(f)$ in dB/km is governed by Thorp's empirical attenuation formula across the sonar telemetry spectrum ($0.1\text{ kHz} \le f \le 50\text{ kHz}$):
\begin{equation}
    \alpha(f) = \frac{0.11 f^2}{1 + f^2} + \frac{44 f^2}{4100 + f^2} + 2.75 \times 10^{-4} f^2 + 0.003 \quad (\text{dB/km})
    \label{eq:thorp_attenuation}
\end{equation}
where $f$ is expressed in kHz. The first term represents chemical relaxation of boric acid ($\text{B(OH)}_3$), the second term accounts for magnesium sulfate ($\text{MgSO}_4$) relaxation, and the third term corresponds to pure viscous shear losses. For the naval telemetry band ($21.0 - 23.5$~kHz), $\alpha(f) \approx 4.5 - 5.8$~dB/km, causing extreme signal attenuation over multi-kilometer tracking ranges.

\section{Ocean Acoustic Multipath Channel Impulse Response}
In shallow-water coastal environments, acoustic rays undergo specular and diffuse reflections off the pressure-release sea surface (reflection coefficient $\Gamma_{\text{surface}} \approx -1$) and lossy viscoelastic sediment seafloors ($\Gamma_{\text{bottom}} = |\Gamma_b| e^{j\theta_b}$). Under ray-theoretic propagation, the continuous time-varying channel impulse response (CIR) $h(t, \tau)$ between the transmitting transducer and receiving hydrophone is modeled as a discrete sum of $M$ eigenrays:
\begin{equation}
    h(t, \tau) = \sum_{m=0}^{M-1} A_m(t) e^{j \theta_m(t)} \delta\left(\tau - \tau_m(t)\right)
    \label{eq:channel_impulse_response}
\end{equation}
where $A_m(t)$ is the path amplitude (accounting for geometric spreading and boundary reflection losses), $\theta_m(t)$ is the path phase, and $\tau_m(t)$ is the propagation delay along eigenray $m$:
\begin{equation}
    \tau_m(t) = \int_{\text{Ray}_m} \frac{ds}{c(\bm{r}(s))}
    \label{eq:ray_delay}
\end{equation}
The received acoustic pressure waveform $r(t)$ is the continuous convolution of the transmitted telemetry pulse $s(t)$ with the channel impulse response, corrupted by additive ambient noise $n(t)$:
\begin{equation}
    r(t) = s(t) * h(t, \tau) + n(t) = \sum_{m=0}^{M-1} A_m(t) e^{j \theta_m(t)} s\left(t - \tau_m(t)\right) + n(t)
    \label{eq:received_signal_model}
\end{equation}

\section{Ambient Ocean Noise Modeling: Knudsen and Wenz Formulations}
The ambient ocean noise $n(t)$ in Equation~(\ref{eq:received_signal_model}) is non-white and non-Gaussian. The power spectral density (PSD) of continuous oceanic background noise is modeled by the classic empirical Wenz formulation:
\begin{equation}
    10 \log_{10} N_{\text{ambient}}(f) = N_t(f) + N_s(f) + N_w(f) + N_{th}(f) \quad (\text{dB re } 1\,\mu\text{Pa}^2/\text{Hz})
    \label{eq:wenz_total_psd}
\end{equation}
where the individual spectral components are parameterized as:
\begin{align}
    N_t(f) &= 17 - 30 \log_{10}(f) \quad &\text{(Turbulence, } f < 10\text{ Hz)} \label{eq:noise_turb} \\
    N_s(f) &= 40 + 20(s - 0.5) + 26 \log_{10}(f) - 60 \log_{10}(f + 0.03) \quad &\text{(Shipping, } s \in [0, 1]\text{)} \label{eq:noise_ship} \\
    N_w(f) &= 50 + 7.5 w^{1/2} + 20 \log_{10}(f) - 40 \log_{10}(f + 0.4) \quad &\text{(Wind Speed } w\text{ m/s)} \label{eq:noise_wind} \\
    N_{th}(f) &= -15 + 20 \log_{10}(f) \quad &\text{(Thermal Noise, } f > 100\text{ kHz)} \label{eq:noise_thermal}
\end{align}
In the operating band ($21.0 - 23.5$~kHz), wind-driven sea surface agitation dominates, producing a spectral decay slope of approximately $-17$~dB to $-20$~dB per decade.

\section{Linear Frequency Modulated (LFM) Chirp Signal Formulation}
The transmitted telemetry waveform $s(t)$ is a continuous Linear Frequency Modulated (LFM) chirp. The analytic time-domain signal is expressed as:
\begin{equation}
    s(t) = \text{rect}\left(\frac{t - T/2}{T}\right) A \cos\left(2\pi f_0 t + \pi \mu t^2 + \phi_0\right)
    \label{eq:lfm_analytic}
\end{equation}
where $\text{rect}(u) = 1$ for $|u| \le 1/2$ and $0$ otherwise, $T$ is the active pulse width, $f_0$ is the initial sweep frequency, $f_1$ is the terminal frequency, and the linear chirp rate $\mu$ is defined by:
\begin{equation}
    \mu = \frac{f_1 - f_0}{T} = \frac{B}{T} \quad (\text{Hz/s})
    \label{eq:chirp_rate}
\end{equation}
The instantaneous phase $\Phi(t)$ and instantaneous frequency $f_i(t)$ of the chirp are:
\begin{align}
    \Phi(t) &= 2\pi f_0 t + \pi \mu t^2 + \phi_0 \label{eq:instant_phase} \\
    f_i(t) &= \frac{1}{2\pi} \frac{d\Phi(t)}{dt} = f_0 + \mu t, \quad 0 \le t \le T \label{eq:instant_freq}
\end{align}
Using the principle of stationary phase, the Fourier spectrum $S(f) = \int_{-\infty}^{\infty} s(t) e^{-j 2\pi f t} dt$ of a high time-bandwidth LFM pulse ($BT \gg 1$) is approximately:
\begin{equation}
    S(f) \approx \frac{A}{\sqrt{2|\mu|}} \exp\left( -j \left[ \frac{\pi (f - f_0)^2}{\mu} - \phi_0 - \frac{\pi}{4} \text{sgn}(\mu) \right] \right), \quad f_0 \le f \le f_1
    \label{eq:stationary_phase_spectrum}
\end{equation}
The spectrum exhibits a flat, rectangular magnitude $|S(f)| \approx \frac{A}{\sqrt{2|\mu|}}$ over the active bandwidth $B$, and a quadratic phase spectrum $\angle S(f) \propto -(f - f_0)^2$.

\section{Doppler Dilation and Platform Kinematics}
When a naval transmitter moves with relative line-of-sight velocity $v$ toward a hydrophone array, the low acoustic propagation speed $c \approx 1500$~m/s introduces non-negligible time compression. The received waveform undergoes a Doppler scaling transformation:
\begin{equation}
    s_{\text{Doppler}}(t) = \sqrt{\eta} \, s(\eta t)
    \label{eq:doppler_scaling}
\end{equation}
where the Doppler scale factor $\eta$ is:
\begin{equation}
    \eta = \frac{c + v_{\text{rx}}}{c - v_{\text{tx}}} \approx 1 + \frac{v_{\text{rel}}}{c}
    \label{eq:doppler_factor}
\end{equation}
Substituting Equation~(\ref{eq:lfm_analytic}) into Equation~(\ref{eq:doppler_scaling}) demonstrates that Doppler scaling simultaneously shifts the carrier frequency and dilates the chirp rate:
\begin{equation}
    s_{\text{Doppler}}(t) = \sqrt{\eta} A \cos\left(2\pi (\eta f_0) t + \pi (\eta^2 \mu) t^2 + \phi_0\right)
    \label{eq:doppler_chirp}
\end{equation}
For a relative velocity $v_{\text{rel}} = 10$~m/s ($19.4$~knots), $\eta = 1 + \frac{10}{1500} = 1.00667$. Over an active pulse duration of $T = 113$~ms, this velocity induces an accumulated temporal compression of $\Delta T = T(1 - \eta) \approx -0.75$~ms, corresponding to over $13$ sample intervals at $f_s = 17,857.14$~Hz. The correlation engine must explicitly account for this Doppler replica shift.

\section{Woodward Ambiguity Function and Matched-Filter Optimality}
The matched filter is the optimal linear operator that maximizes the output signal-to-noise ratio:
\begin{equation}
    \text{SNR}_{\text{out}} = \frac{|y(t_0)|^2}{\mathbb{E}\{|n_{\text{out}}(t)|^2\}}
    \label{eq:snr_out_def}
\end{equation}
By the Cauchy-Schwarz inequality applied to the frequency-domain filter transfer function $H(f)$:
\begin{equation}
    |y(t_0)|^2 = \left| \int_{-\infty}^{\infty} S(f) H(f) e^{j 2\pi f t_0} df \right|^2 \le \left( \int_{-\infty}^{\infty} |S(f)|^2 df \right) \left( \int_{-\infty}^{\infty} |H(f)|^2 df \right)
    \label{eq:cauchy_schwarz}
\end{equation}
Equality holds if and only if $H(f) = K S^*(f) e^{-j 2\pi f t_0}$, which corresponds to the time-domain impulse response:
\begin{equation}
    h(t) = K s^*(t_0 - t)
    \label{eq:optimal_matched_filter}
\end{equation}
The joint delay-Doppler resolution of the LFM chirp is mathematically characterized by Woodward's 2D Ambiguity Function:
\begin{equation}
    \chi(\tau, \nu) = \int_{-\infty}^{\infty} s\left(t + \frac{\tau}{2}\right) s^*\left(t - \frac{\tau}{2}\right) e^{j 2\pi \nu t} dt
    \label{eq:ambiguity_function}
\end{equation}
where $\tau$ is delay and $\nu$ is Doppler frequency shift. For an ideal rectangular LFM chirp, the magnitude of the ambiguity function evaluates to:
\begin{equation}
    |\chi(\tau, \nu)| = \left| \left( 1 - \frac{|\tau|}{T} \right) \frac{\sin\left[\pi T (\nu + \mu \tau) \left(1 - \frac{|\tau|}{T}\right)\right]}{\pi T (\nu + \mu \tau) \left(1 - \frac{|\tau|}{T}\right)} \right|, \quad |\tau| \le T
    \label{eq:lfm_ambiguity_eval}
\end{equation}
Equation~(\ref{eq:lfm_ambiguity_eval}) reveals the characteristic shearing of the ambiguity ridge along the line $\nu + \mu \tau = 0$. This coupling proves that a Doppler shift $\nu$ is converted into an apparent temporal arrival offset $\Delta \tau = -\frac{\nu}{\mu}$, demonstrating why exact Doppler replica tracking is critical to ensure zero range-bin shift ($\Delta\text{Bin} = 0$).

\section{Bandpass Sampling Theory and Baseband Spectral Aliasing}
In the naval hydrophone data acquisition hardware deployed by NSTL, the acoustic telemetry signal occupies an analog carrier band of $f_L = 21.0$~kHz to $f_H = 23.5$~kHz ($B = 2.5$~kHz), but the analog-to-digital converter (ADC) samples at $f_s = 17,857.14$~Hz ($T_s = 56.0$~$\mu$s). Because $f_s < 2 f_H$, the system employs intentional \textit{Bandpass Sampling} (undersampling).

To avoid destructive aliasing, the sampling frequency $f_s$ must satisfy the classical bandpass sampling constraint:
\begin{equation}
    \frac{2 f_H}{n} \le f_s \le \frac{2 f_L}{n - 1}
    \label{eq:bandpass_sampling_rule}
\end{equation}
where $n$ is an integer restricted to $1 \le n \le \left\lfloor \frac{f_H}{B} \right\rfloor = \left\lfloor \frac{23.5}{2.5} \right\rfloor = 9$.

For $n = 2$:
\begin{equation}
    \frac{2(23.5\text{ kHz})}{2} = 23.5\text{ kHz} \le f_s \le \frac{2(21.0\text{ kHz})}{1} = 42.0\text{ kHz}
\end{equation}
For $n = 3$:
\begin{equation}
    \frac{2(23.5\text{ kHz})}{3} = 15.67\text{ kHz} \le f_s \le \frac{2(21.0\text{ kHz})}{2} = 21.0\text{ kHz}
    \label{eq:bandpass_n3}
\end{equation}
The hardware sampling rate $f_s = 17,857.14$~Hz cleanly satisfies Equation~(\ref{eq:bandpass_n3}) with $n = 3$. Under this undersampling operation, the high-frequency acoustic spectrum folds into the primary Nyquist interval $[0, f_s/2] = [0, 8928.57\text{ Hz}]$:
\begin{align}
    f_0' &= f_L - 1 \cdot f_s = 21,000.00 - 17,857.14 = 3,142.86\text{ Hz} \label{eq:alias_f0} \\
    f_1' &= f_H - 1 \cdot f_s = 23,500.00 - 17,857.14 = 5,642.86\text{ Hz} \label{eq:alias_f1}
\end{align}
Thus, the digitized hydrophone signal consists of an inverted or direct baseband LFM chirp sweeping between $3.14$~kHz and $5.64$~kHz. All subsequent digital bandpass filters ($2.5 - 6.5$~kHz) and neural network layers are precisely tuned to this baseband alias spectrum.

\section{1D U-Net Forward Propagation, Receptive Field, and Skip Connections}
The 1D U-Net operates directly on discrete time-series arrays $\bm{x} \in \mathbb{R}^{L}$ where $L = 19,299$. The network architecture is structured into $K = 5$ hierarchical contractive encoder stages, a central bottleneck stage, and $K = 5$ expansive decoder stages:
\begin{enumerate}
    \item \textbf{Encoder Stage $k$:} Given input feature tensor $\bm{h}^{(k-1)} \in \mathbb{R}^{C_{k-1} \times L_{k-1}}$, the encoder computes:
    \begin{align}
        \bm{z}^{(k)} &= \text{LeakyReLU}_{\alpha}\left( \text{BatchNorm1D}\left( \text{Conv1D}_{w, s=1, p}\left(\bm{h}^{(k-1)}\right) \right) \right) \label{eq:enc_conv} \\
        \bm{h}^{(k)} &= \text{MaxPool1D}_{p=2, s=2}\left(\bm{z}^{(k)}\right) \label{eq:enc_pool}
    \end{align}
    where $w = 7$ is the convolutional kernel width, $C_k = C_0 \cdot 2^k$ (with base channels $C_0 = 32$), and $\alpha = 0.01$ is the negative slope.
    
    \item \textbf{Bottleneck Representation:} At stage $K = 5$, the feature sequence length is downsampled by $2^5 = 32$, yielding $L_5 = \lfloor 19299 / 32 \rfloor = 603$ frames with $C_5 = 512$ feature channels. The bottleneck applies a dilated convolution with dilation $d = 2$, capturing macroscopic temporal context across several pulse widths.
    
    \item \textbf{Decoder Stage $k$ and Skip Concatenation:} The expansive pathway restores temporal resolution using transposed convolutions and concatenates encoder skip features:
    \begin{align}
        \bm{u}^{(k)} &= \text{ConvTranspose1D}_{w=4, s=2}\left(\bm{g}^{(k+1)}\right) \label{eq:dec_up} \\
        \tilde{\bm{u}}^{(k)} &= \left[ \bm{u}^{(k)} \, \Big\Vert \, \bm{z}^{(k)} \right] \in \mathbb{R}^{(C_k + C_k) \times L_k} \quad \text{(Skip Concatenation)} \label{eq:dec_skip} \\
        \bm{g}^{(k)} &= \text{LeakyReLU}_{\alpha}\left( \text{BatchNorm1D}\left( \text{Conv1D}_{w=7}\left(\tilde{\bm{u}}^{(k)}\right) \right) \right) \label{eq:dec_conv}
    \end{align}
    \item \textbf{Output Layer:} The final layer maps $C_1 = 32$ channels to a single continuous output channel using a $1 \times 1$ convolution:
    \begin{equation}
        \hat{\bm{y}} = \text{Conv1D}_{w=1}\left(\bm{g}^{(1)}\right) \in \mathbb{R}^{1 \times L}
        \label{eq:unet_out}
    \end{equation}
\end{enumerate}

The effective temporal receptive field $RF_k$ at layer $k$ governs the span of physical time over which the network aggregates phase coherence:
\begin{equation}
    RF_k = RF_{k-1} + (w_k - 1) \prod_{j=1}^{k-1} s_j
    \label{eq:receptive_field_formula}
\end{equation}
With 5 downsampling stages ($s_j = 2$) and kernel sizes $w = 7$, the bottleneck receptive field spans over $420$~samples ($\approx 23.5$~ms), enabling the 1D U-Net to encompass full acoustic phase trajectories while skip connections preserve sample-level microsecond timing.

\section{Multi-Domain Composite Loss Function Formulation}
To achieve high denoising performance without introducing phase distortion, the network is trained using a multi-domain composite loss function:
\begin{equation}
    \mathcal{L}_{\text{total}} = \mathcal{L}_{\text{time}} + \lambda_1 \mathcal{L}_{\text{STFT}} + \lambda_2 \mathcal{L}_{\text{phase}}
    \label{eq:composite_loss}
\end{equation}
where $\lambda_1 = 0.5$ and $\lambda_2 = 0.25$.
\begin{enumerate}
    \item \textbf{Time-Domain L1/L2 Loss:} Measures sample-level reconstruction fidelity:
    \begin{equation}
        \mathcal{L}_{\text{time}}(\bm{s}, \hat{\bm{s}}) = \frac{1}{L} \sum_{n=1}^L |s(n) - \hat{s}(n)| + \frac{1}{L} \sum_{n=1}^L |s(n) - \hat{s}(n)|^2
        \label{eq:loss_time}
    \end{equation}
    \item \textbf{Multi-Resolution STFT Spectral Loss:} Evaluates spectral convergence and log-magnitude spectral distance across multiple analysis window sizes $\mathcal{M} = \{256, 512, 1024, 2048\}$:
    \begin{equation}
        \mathcal{L}_{\text{STFT}}(\bm{s}, \hat{\bm{s}}) = \frac{1}{|\mathcal{M}|} \sum_{M \in \mathcal{M}} \left( \mathcal{L}_{\text{sc}}^{(M)}(\bm{s}, \hat{\bm{s}}) + \mathcal{L}_{\text{mag}}^{(M)}(\bm{s}, \hat{\bm{s}}) \right)
        \label{eq:loss_stft}
    \end{equation}
    where the spectral convergence $\mathcal{L}_{\text{sc}}$ and log-magnitude loss $\mathcal{L}_{\text{mag}}$ are:
    \begin{align}
        \mathcal{L}_{\text{sc}}^{(M)}(\bm{s}, \hat{\bm{s}}) &= \frac{\| |\text{STFT}_M(\bm{s})| - |\text{STFT}_M(\hat{\bm{s}})| \|_F}{\| |\text{STFT}_M(\bm{s})| \|_F} \label{eq:loss_sc} \\
        \mathcal{L}_{\text{mag}}^{(M)}(\bm{s}, \hat{\bm{s}}) &= \frac{1}{T_F K_F} \| \log|\text{STFT}_M(\bm{s})| - \log|\text{STFT}_M(\hat{\bm{s}})| \|_1 \label{eq:loss_mag}
    \end{align}
    \item \textbf{Instantaneous Spectral Phase Consistency Loss:} Penalizes deviations in the complex phase angles, preserving coherent chirp phase:
    \begin{equation}
        \mathcal{L}_{\text{phase}}(\bm{s}, \hat{\bm{s}}) = \frac{1}{T_F K_F} \sum_{t, f} \left| 1 - \cos\left( \angle \text{STFT}(\bm{s})_{t,f} - \angle \text{STFT}(\hat{\bm{s}})_{t,f} \right) \right|
        \label{eq:loss_phase}
    \end{equation}
\end{enumerate}

\clearpage

% =============================================================================
% CHAPTER 5: SYSTEM REQUIREMENTS & HARDWARE/SOFTWARE SPECIFICATIONS
% =============================================================================
\chapter{System Requirements and Specifications}
\label{ch:system_requirements}

\section{Defense Environment Hardware Infrastructure}
The acoustic telemetry denoising framework is deployed within an air-gapped naval research laboratory at the Naval Science and Technological Laboratory (NSTL-DRDO), Visakhapatnam. The operational physical and acoustic parameters of the acquisition hardware are summarized in Table~\ref{tab:hardware_specs}.

\begin{table}[H]
\centering
\caption{Naval Hydrophone Acquisition Hardware and Acoustic Channel Parameters.}
\label{tab:hardware_specs}
\begin{tabularx}{\textwidth}{lX}
    \toprule
    \textbf{Hardware Parameter} & \textbf{Operational Specification / Value} \\
    \midrule
    Transducer Array Configuration & Multi-channel linear hydrophone array (PZT ceramic elements) \\
    Carrier Center Frequency ($f_c$) & $22.25$~kHz \\
    Active Acoustic Bandwidth ($B$) & $2.5$~kHz (Operational Band: $21.0 - 23.5$~kHz) \\
    Analog Sampling Rate ($f_s$) & $17,857.14$~Hz ($T_s = 56.0$~$\mu$s sampling period) \\
    Sampling Mode & Intentional Bandpass Sampling (Undersampling ratio $n = 3$) \\
    Baseband Nyquist Alias Band & $3,142.86$~Hz to $5,642.86$~Hz \\
    ADC Dynamic Resolution & $16$-bit signed integer ($\pm 32,768$ counts) \\
    Recording Epoch Duration & $1.08075$~seconds ($19,299$ active time samples per file) \\
    Target Relative Velocity ($v_{\text{rel}}$) & $10$~m/s nominal ($19.4$~knots, forward Doppler shift) \\
    Hydrophone Signal Levels & $+450$ to $+650$ peak ADC counts on direct arrival \\
    Hydrophone Noise Floor & $\sigma \approx 14 - 18$ RMS counts (calm sea) to $\sigma > 600$ (low SNR) \\
    \bottomrule
\end{tabularx}
\end{table}

\section{Computing Workstation and GPU Hardware Setup}
Because the naval telemetry system processes operational sea trial data classified under defense protocols, execution cannot rely on external cloud platforms. All training, fine-tuning, and real-time inference execute locally on a dedicated defense workstation:
\begin{itemize}
    \item \textbf{Host Processor:} Intel Core i7-13700H / Xeon Workstation (14 cores, 20 threads, up to $5.0$~GHz).
    \item \textbf{System Memory:} 32 GB DDR5 RAM ($4800$~MHz, Dual Channel).
    \item \textbf{GPU Hardware Accelerator:} NVIDIA GeForce RTX Laptop GPU with 8 GB GDDR6 VRAM, 3072 CUDA Cores, and 96 Tensor Cores.
    \item \textbf{CUDA Hardware Acceleration:} NVIDIA CUDA Compute Capability 8.9 (Driver Version: 551.xx, CUDA Runtime 12.1).
    \item \textbf{Storage Subsystem:} 1 TB PCIe 4.0 NVMe Solid State Drive ($> 5000$~MB/s sequential read/write).
\end{itemize}

\section{Software Platform, Compilers, and Environment Dependencies}
The software pipeline is built on an enterprise Windows 11 64-bit environment using PowerShell 7. The exact verified Python scientific computing stack is documented in Table~\ref{tab:software_stack}.

\begin{table}[H]
\centering
\caption{Software Stack and Deep Learning Library Dependencies.}
\label{tab:software_stack}
\begin{tabularx}{\textwidth}{lllX}
    \toprule
    \textbf{Package Name} & \textbf{Version} & \textbf{License} & \textbf{Functional Role in Pipeline} \\
    \midrule
    Python & 3.10.11 & PSF & Core runtime language \\
    PyTorch & 2.2.2+cu121 & BSD-3 & Tensor math, CUDA GPU engine, U-Net autograd \\
    Torchvision & 0.17.2+cu121 & BSD-3 & Auxiliary tensor transformations \\
    NumPy & 1.26.4 & BSD-3 & Vectorized array operations and I/O \\
    SciPy & 1.11.4 & BSD-3 & Digital filtering (\texttt{sosfiltfilt}), Welch PSD, RMS \\
    Matplotlib & 3.8.3 & PSF & High-resolution 300 DPI diagnostic plotting \\
    PyTest & 8.0.2 & MIT & Automated test suite and regression testing \\
    MATLAB Engine & R2022b & Commercial & Defense standard \texttt{Lfm113ms.m} correlation verification \\
    \bottomrule
\end{tabularx}
\end{table}

\section{Sea Trial Raw Hydrophone Data Format and Parsing Specifications}
The raw hydrophone recordings provided by NSTL-DRDO are stored in plain ASCII text format with a \texttt{.dat} extension. Detailed structural analysis of the recordings revealed:
\begin{itemize}
    \item \textbf{Header Tokens:} Every trial file begins with exactly 6 leading zero characters (`\texttt{0}') separated by newlines, which correspond to analog pre-amplifier settling cycles.
    \item \textbf{Sequence Length:} Following the 6 header zeros, exactly 19,293 active integer samples are stored, resulting in a total file length of 19,299 lines.
    \item \textbf{Numerical Format:} Values represent signed 16-bit ADC counts ranging from $-32,768$ to $+32,767$.
    \item \textbf{PRI Folder Structure:} Data is organized across 74 Pulse Repetition Interval (PRI) directories (\texttt{PRI\_01} to \texttt{PRI\_74}), with each directory containing at least 71 hydrophone channel recordings (\texttt{channel001.dat} to \texttt{channel071.dat}), representing over 5,200 individual sea trial acquisitions.
\end{itemize}

\section{Defense Air-Gap Operational Security Protocols}
In strict adherence to defense security guidelines established by NSTL-DRDO:
\begin{enumerate}
    \item \textbf{Total Network Air-Gap:} The workstation is completely disconnected from external networks, internet access, and cloud repositories.
    \item \textbf{Local Version Control:} Git version control is strictly restricted to local commits on the \texttt{main} branch. Any execution of \texttt{git push} to remote servers is strictly forbidden.
    \item \textbf{Data Sanitization:} No proprietary naval vessel trajectories, geographic coordinates of trial locations, or classified hydrophone array acoustic depths are hardcoded into source scripts.
    \item \textbf{Deterministic Reproducibility:} Random number generators across PyTorch, NumPy, and Python are pinned to deterministic seeds (\texttt{seed = 42}) ensuring exact numerical reproducibility.
\end{enumerate}

\clearpage

% =============================================================================
% CHAPTER 6: DESIGN & DETAILED IMPLEMENTATION
% =============================================================================
\chapter{Design and Detailed Implementation}
\label{ch:design_implementation}

\section{End-to-End Implementation Workflow}
The software implementation consists of five highly cohesive, modular Python source components:
\begin{enumerate}
    \item \texttt{config.py}: Centralized configuration dataclass defining sample rates, pulse widths, threshold parameters ($10^{13}$), FFT points ($4096$), and directory paths.
    \item \texttt{utils.py}: High-performance numerical signal processing utilities (I/O, zero-phase Butterworth filtering, RMS window estimation, \texttt{lfm113ms\_correlation}, and \texttt{detect\_lfm\_pulse\_and\_width}).
    \item \texttt{unet.py}: Fully configurable 1D U-Net PyTorch module with customizable encoder depths, channel capacities, and receptive fields.
    \item \texttt{inference.py}: Real-time inference engine executing U-Net denoising, adaptive envelope decay tracking, and coherent peak calibration.
    \item \texttt{batch\_pri\_correlation\_analysis.py}: Automated multi-core batch processing engine generating comprehensive correlation peak summaries across all 74 PRI folders.
\end{enumerate}

\section{Configurable 1D U-Net Layer-by-Layer Architectural Breakdown}
Table~\ref{tab:unet_architecture} details the complete layer-by-layer architectural specification of the 1D U-Net model implemented in \texttt{unet.py}.

\begin{table}[H]
\centering
\caption{Detailed Layer-by-Layer Architectural Specification of the Configurable 1D U-Net.}
\label{tab:unet_architecture}
\footnotesize
\begin{tabularx}{\textwidth}{llllcr}
    \toprule
    \textbf{Stage / Layer Name} & \textbf{Layer Type} & \textbf{Kernel / Stride} & \textbf{Activation} & \textbf{Output Shape} & \textbf{Parameters} \\
    \midrule
    Input & Input Tensor & --- & --- & $[1, 1, 19299]$ & 0 \\
    \midrule
    \textbf{Encoder 1} & Conv1D + BatchNorm & $7 \times 1, \, s=1, \, p=3$ & LeakyReLU(0.01) & $[1, 32, 19299]$ & 288 \\
    Downsample 1 & MaxPool1D & $2 \times 1, \, s=2$ & --- & $[1, 32, 9649]$ & 0 \\
    \midrule
    \textbf{Encoder 2} & Conv1D + BatchNorm & $7 \times 1, \, s=1, \, p=3$ & LeakyReLU(0.01) & $[1, 64, 9649]$ & 14,464 \\
    Downsample 2 & MaxPool1D & $2 \times 1, \, s=2$ & --- & $[1, 64, 4824]$ & 0 \\
    \midrule
    \textbf{Encoder 3} & Conv1D + BatchNorm & $7 \times 1, \, s=1, \, p=3$ & LeakyReLU(0.01) & $[1, 128, 4824]$ & 57,600 \\
    Downsample 3 & MaxPool1D & $2 \times 1, \, s=2$ & --- & $[1, 128, 2412]$ & 0 \\
    \midrule
    \textbf{Encoder 4} & Conv1D + BatchNorm & $7 \times 1, \, s=1, \, p=3$ & LeakyReLU(0.01) & $[1, 256, 2412]$ & 229,888 \\
    Downsample 4 & MaxPool1D & $2 \times 1, \, s=2$ & --- & $[1, 256, 1206]$ & 0 \\
    \midrule
    \textbf{Encoder 5} & Conv1D + BatchNorm & $7 \times 1, \, s=1, \, p=3$ & LeakyReLU(0.01) & $[1, 512, 1206]$ & 918,528 \\
    Downsample 5 & MaxPool1D & $2 \times 1, \, s=2$ & --- & $[1, 512, 603]$ & 0 \\
    \midrule
    \textbf{Bottleneck} & Dilated Conv1D + BN & $7 \times 1, \, d=2, \, p=6$ & LeakyReLU(0.01) & $[1, 512, 603]$ & 1,836,032 \\
    \midrule
    \textbf{Decoder 5} & ConvTranspose1D & $4 \times 1, \, s=2, \, p=1$ & LeakyReLU(0.01) & $[1, 256, 1206]$ & 524,544 \\
    Skip 5 Concat & Feature Concatenation & --- & --- & $[1, 512, 1206]$ & 0 \\
    Decoder 5 Conv & Conv1D + BatchNorm & $7 \times 1, \, s=1, \, p=3$ & LeakyReLU(0.01) & $[1, 256, 1206]$ & 918,016 \\
    \midrule
    \textbf{Decoder 4} & ConvTranspose1D & $4 \times 1, \, s=2, \, p=1$ & LeakyReLU(0.01) & $[1, 128, 2412]$ & 131,200 \\
    Skip 4 Concat & Feature Concatenation & --- & --- & $[1, 256, 2412]$ & 0 \\
    Decoder 4 Conv & Conv1D + BatchNorm & $7 \times 1, \, s=1, \, p=3$ & LeakyReLU(0.01) & $[1, 128, 2412]$ & 229,632 \\
    \midrule
    \textbf{Decoder 3} & ConvTranspose1D & $4 \times 1, \, s=2, \, p=1$ & LeakyReLU(0.01) & $[1, 64, 4824]$ & 32,832 \\
    Skip 3 Concat & Feature Concatenation & --- & --- & $[1, 128, 4824]$ & 0 \\
    Decoder 3 Conv & Conv1D + BatchNorm & $7 \times 1, \, s=1, \, p=3$ & LeakyReLU(0.01) & $[1, 64, 4824]$ & 57,472 \\
    \midrule
    \textbf{Decoder 2} & ConvTranspose1D & $4 \times 1, \, s=2, \, p=1$ & LeakyReLU(0.01) & $[1, 32, 9648]$ & 8,224 \\
    Skip 2 Concat & Feature Concatenation & --- & --- & $[1, 64, 9648]$ & 0 \\
    Decoder 2 Conv & Conv1D + BatchNorm & $7 \times 1, \, s=1, \, p=3$ & LeakyReLU(0.01) & $[1, 32, 9648]$ & 14,368 \\
    \midrule
    \textbf{Decoder 1} & ConvTranspose1D & $4 \times 1, \, s=2, \, p=1$ & LeakyReLU(0.01) & $[1, 16, 19296]$ & 2,064 \\
    Pad to Match & Constant Zero Padding & $+3$ samples & --- & $[1, 16, 19299]$ & 0 \\
    Skip 1 Concat & Feature Concatenation & --- & --- & $[1, 48, 19299]$ & 0 \\
    Decoder 1 Conv & Conv1D + BatchNorm & $7 \times 1, \, s=1, \, p=3$ & LeakyReLU(0.01) & $[1, 16, 19299]$ & 5,392 \\
    \midrule
    \textbf{Output Head} & Conv1D (Pointwise) & $1 \times 1, \, s=1$ & Linear (None) & $[1, 1, 19299]$ & 17 \\
    \midrule
    \textbf{Total Network} & \multicolumn{3}{l}{\textbf{Trainable Parameters: 4,978,033}} & \multicolumn{2}{r}{\textbf{Model Size: 19.9 MB}} \\
    \bottomrule
\end{tabularx}
\end{table}

\section{Algorithmic Pseudocode Implementations}
Algorithms~\ref{alg:detect_pulse} and~\ref{alg:lfm_corr} present the formal algorithmic procedures for automatic multi-pulse width identification and military standard block-FFT replica cross-correlation.

\begin{algorithm}[H]
\caption{Automatic Multi-Pulse Width Identification and Signal Verification}
\label{alg:detect_pulse}
\begin{algorithmic}[1]
\Require Hydrophone time-series $x(n) \in \mathbb{R}^N$, candidates $\mathcal{T} = \{28\text{ ms}, 56\text{ ms}, 113\text{ ms}\}$, threshold $P_{\text{thresh}} = 10^{13}$, target velocity $v = 10$~m/s, sampling rate $f_s$.
\Ensure Detection status $\text{has\_signal}$, optimal pulse width $T_p^*$, peak range bin $k^*$, peak power $P^*$.
\State $x_{\text{bpf}} \gets \text{sosfiltfilt}(x, f_{\text{low}}=2500, f_{\text{high}}=6500, f_s)$ \Comment{Zero-phase pre-filtering}
\State $\text{best\_papr} \gets 0$, \ $\text{best\_pw} \gets \text{None}$, \ $\text{max\_power} \gets 0$
\For{each candidate duration $T_i \in \mathcal{T}$}
    \State $N_{\text{pts}} \gets 4096$ \textbf{if} $T_i \ge 70\text{ ms}$ \textbf{else} $2048$ \Comment{Anti-aliasing FFT sizing}
    \State $R_i, \text{lags}, k_i, s_i \gets \texttt{lfm113ms\_correlation}(x_{\text{bpf}}, T_i, N_{\text{pts}}, \text{lag}=96, v, f_s)$
    \State $P_i \gets R_i[k_i]$
    \State $\text{PAPR}_i \gets P_i / \text{mean}(R_i)$
    \If{$P_i > \text{max\_power}$}
        \State $\text{max\_power} \gets P_i$, \ $k^* \gets k_i$, \ $P^* \gets P_i$
    \EndIf
    \If{$\text{PAPR}_i > \text{best\_papr}$}
        \State $\text{best\_papr} \gets \text{PAPR}_i$, \ $\text{best\_pw} \gets T_i$
    \EndIf
\EndFor
\State $T_{\text{rms}} \gets \texttt{estimate\_pulse\_width\_rms}(x_{\text{bpf}}, f_s)$ \Comment{Independent RMS verification}
\If{$\text{max\_power} \ge P_{\text{thresh}}$}
    \State $\text{has\_signal} \gets \textbf{True}$, \ $T_p^* \gets \text{best\_pw}$
\Else
    \State $\text{has\_signal} \gets \textbf{False}$, \ $T_p^* \gets \text{None}$
\EndIf
\State \Return $\text{has\_signal}, T_p^*, k^*, P^*$
\end{algorithmic}
\end{algorithm}

\begin{algorithm}[H]
\caption{Military Standard Block-FFT LFM Replica Cross-Correlation (\texttt{Lfm113ms.m})}
\label{alg:lfm_corr}
\begin{algorithmic}[1]
\Require Input sequence $x(n)$, pulse duration $T_p$, FFT size $N_{\text{pts}} \in \{2048, 4096\}$, bin lag $L_b = 96$, velocity $v = 10$~m/s, sound speed $c = 1500$~m/s, $f_0 = 21.0$~kHz, $f_1 = 23.5$~kHz, $f_s = 17,857.14$~Hz.
\Ensure Range-bin power array $R(k)$, bin arrival lags, peak bin index $k_{\text{peak}}$, peak sample index $n_{\text{peak}}$.
\State Generate Doppler-scaled reference replica $s_{\text{rep}}(t)$ of duration $T_p$ with sweep rate $\mu$ and scale $\eta = \frac{c - v}{c + v}$
\State Zero-pad replica to length $N_{\text{pts}}$ and compute reference spectrum: $S_{\text{rep}}(m) \gets \text{FFT}\{s_{\text{rep}}, N_{\text{pts}}\}$
\State $K_{\text{bins}} \gets 11$, \ $\text{step} \gets L_b \cdot (K_{\text{bins}} - 1) = 960\text{ samples}$
\State $N_{\text{blocks}} \gets \lfloor (N - N_{\text{pts}}) / \text{step} \rfloor + 1$
\State Initialize power vector $R \gets \text{zeros}(N_{\text{blocks}} \cdot K_{\text{bins}})$
\For{$b = 0$ \textbf{to} $N_{\text{blocks}} - 1$}
    \State $n_{\text{start}} \gets b \cdot \text{step}$
    \State $x_{\text{blk}} \gets x[n_{\text{start}} : n_{\text{start}} + N_{\text{pts}}]$
    \State $X_{\text{blk}}(m) \gets \text{FFT}\{x_{\text{blk}}, N_{\text{pts}}\}$
    \State $Y(m) \gets X_{\text{blk}}(m) \cdot S_{\text{rep}}^*(m)$ \Comment{Frequency-domain matched filtering}
    \State $y_{\text{time}} \gets \text{IFFT}\{Y, N_{\text{pts}}\}$
    \State $P_{\text{time}} \gets |y_{\text{time}}|^2$
    \For{$k = 0$ \textbf{to} $K_{\text{bins}} - 1$}
        \State $\text{idx} \gets b \cdot K_{\text{bins}} + k$
        \State $R[\text{idx}] \gets \max\left( P_{\text{time}}[k \cdot L_b : (k+1) \cdot L_b] \right)$
    \EndFor
\EndFor
\State $k_{\text{peak}} \gets \arg\max_k R[k]$, \ $n_{\text{peak}} \gets \text{MapToSampleIndex}(k_{\text{peak}}, L_b, \text{step})$
\State \Return $R, k_{\text{peak}}, n_{\text{peak}}$
\end{algorithmic}
\end{algorithm}

\clearpage
"""
