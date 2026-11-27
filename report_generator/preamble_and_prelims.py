"""
Preamble and Preliminaries module for the LaTeX report.
Institutional Details:
- University: Rajiv Gandhi University of Knowledge Technologies (RGUKT) - Srikakulam
- Candidate: Kannajosyula Harsha Vardhan (ID: S210313)
- Internal Guide: Mrs. Y. Ramanamma, M.Tech, (Ph.D), Assistant Professor, Dept of ECE
- Head of the Department: Mr. T. S. Gagandeep, M.Tech, (PhD), Assistant Professor & HOD
- External Organization: Naval Science and Technological Laboratory (NSTL), DRDO, Visakhapatnam
- External Guides: Ms. Sujatha, Scientist 'F' & Ms. Radhika, Scientist 'E'
"""

def get_preamble_and_prelims():
    return r"""\documentclass[12pt,a4paper,oneside]{report}

% Page Geometry & Margins (Defense/University Standard: 1.25 in left for binding, 1.0 in others)
\usepackage[left=1.25in,right=1.0in,top=1.0in,bottom=1.0in]{geometry}

% Typography & Font Styling (Times New Roman, 1.5 line spacing)
\usepackage{mathptmx}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{microtype}
\usepackage{setspace}
\onehalfspacing

% Mathematics & Scientific Symbols
\usepackage{amsmath,amssymb,amsfonts,bm}
\usepackage{mathtools}

% Graphics & Figures
\usepackage{graphicx}
\usepackage{subcaption}
\usepackage{float}
\graphicspath{{figures/}{presentation_assets/}{../figures/}}

% Tables & Formatting
\usepackage{booktabs}
\usepackage{array}
\usepackage{tabularx}
\usepackage{longtable}
\usepackage{multirow}
\usepackage{colortbl}
\usepackage{xcolor}

% Code & Pseudocode
\usepackage{listings}
\usepackage{algorithm}
\usepackage{algpseudocode}

% Headers & Footers
\usepackage{fancyhdr}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\nouppercase{\leftmark}}
\fancyhead[R]{\thepage}
\renewcommand{\headrulewidth}{0.5pt}

% Section Titles Formatting (18pt Title, 16pt Heading, 14pt Subheading, 12pt Sub-subheading)
\usepackage{titlesec}
\titleformat{\chapter}[display]
  {\normalfont\fontsize{18}{22}\selectfont\bfseries\centering}
  {\chaptertitlename\ \thechapter}{12pt}{\fontsize{18}{22}\selectfont\bfseries}
\titlespacing*{\chapter}{0pt}{-20pt}{25pt}

\titleformat{\section}
  {\normalfont\fontsize{16}{20}\selectfont\bfseries}{\thesection}{1em}{}
\titlespacing*{\section}{0pt}{14pt}{8pt}

\titleformat{\subsection}
  {\normalfont\fontsize{14}{18}\selectfont\bfseries}{\thesubsection}{1em}{}
\titlespacing*{\subsection}{0pt}{12pt}{6pt}

\titleformat{\subsubsection}
  {\normalfont\fontsize{12}{16}\selectfont\bfseries}{\thesubsubsection}{1em}{}
\titlespacing*{\subsubsection}{0pt}{10pt}{4pt}

% Hyperlinks & Citations
\usepackage[hyphens]{url}
\usepackage[colorlinks=true,linkcolor=blue!80!black,citecolor=green!50!black,urlcolor=blue]{hyperref}
\usepackage{cite}

% Depth of numbering
\setcounter{secnumdepth}{3}
\setcounter{tocdepth}{2}

\begin{document}

% -----------------------------------------------------------------------------
% PRELIMINARY PAGES (ROMAN NUMBERING)
% -----------------------------------------------------------------------------
\pagenumbering{roman}
\thispagestyle{empty}

% -----------------------------------------------------------------------------
% TITLE PAGE
% -----------------------------------------------------------------------------
\begin{titlepage}
\begin{center}
    \vspace*{0.3cm}
    {\fontsize{18}{22}\selectfont \textbf{PHYSICS-INFORMED DEEP LEARNING ARCHITECTURES FOR NON-STATIONARY UNDERWATER ACOUSTIC NOISE REDUCTION AND COHERENT TELEMETRY SIGNAL ENHANCEMENT}\par}
    
    \vspace{1.0cm}
    {\fontsize{13}{17}\selectfont \textit{A Major Project Report Submitted in Partial Fulfillment of the Requirements for the Degree of}\par}
    \vspace{0.3cm}
    {\fontsize{16}{20}\selectfont \textbf{BACHELOR OF TECHNOLOGY}\par}
    {\fontsize{13}{17}\selectfont \textit{in}\par}
    {\fontsize{16}{20}\selectfont \textbf{ELECTRONICS AND COMMUNICATION ENGINEERING}\par}
    
    \vspace{0.8cm}
    {\fontsize{13}{17}\selectfont \textit{By}\par}
    \vspace{0.2cm}
    {\fontsize{16}{20}\selectfont \textbf{KANNAJOSYULA HARSHA VARDHAN}\par}
    {\fontsize{14}{18}\selectfont \textbf{(Regd. No. S210313)}\par}
    
    \vspace{0.8cm}
    \begin{figure}[H]
        \centering
        \includegraphics[width=2.8cm]{rgukt_logo.png}
    \end{figure}
    
    \vspace{0.4cm}
    {\fontsize{12}{15}\selectfont \textbf{Under the Academic Supervision of:}\par}
    {\fontsize{14}{18}\selectfont \textbf{Mrs. Y. Ramanamma}, M.Tech, (Ph.D)\par}
    {\fontsize{12}{15}\selectfont Assistant Professor, Department of ECE, RGUKT Srikakulam\par}
    
    \vspace{0.3cm}
    {\fontsize{12}{15}\selectfont \textbf{And Technical Mentorship of External Defense Scientists:}\par}
    {\fontsize{14}{18}\selectfont \textbf{Ms. Sujatha}, Scientist 'F' \quad \& \quad \textbf{Ms. Radhika}, Scientist 'E'\par}
    {\fontsize{12}{15}\selectfont Naval Science and Technological Laboratory (NSTL), DRDO, Visakhapatnam\par}
    
    \vfill
    {\fontsize{14}{18}\selectfont \textbf{DEPARTMENT OF ELECTRONICS AND COMMUNICATION ENGINEERING}\par}
    {\fontsize{15}{19}\selectfont \textbf{RAJIV GANDHI UNIVERSITY OF KNOWLEDGE TECHNOLOGIES - SRIKAKULAM}\par}
    {\fontsize{11}{14}\selectfont S. M. Puram (V), Etcherla (M), Srikakulam District, Andhra Pradesh -- 532410\par}
    {\fontsize{12}{15}\selectfont \textbf{NOVEMBER 2026}\par}
\end{center}
\end{titlepage}

\clearpage

% -----------------------------------------------------------------------------
% CERTIFICATE PAGE
% -----------------------------------------------------------------------------
\thispagestyle{empty}
\begin{center}
    {\fontsize{16}{20}\selectfont \textbf{RAJIV GANDHI UNIVERSITY OF KNOWLEDGE TECHNOLOGIES}\par}
    {\fontsize{14}{18}\selectfont \textbf{SRIKAKULAM CAMPUS}\par}
    {\fontsize{12}{15}\selectfont Department of Electronics and Communication Engineering\par}
    {\fontsize{11}{14}\selectfont S. M. Puram (V), Etcherla (M), Srikakulam District, Andhra Pradesh -- 532410\par}
    
    \vspace{0.6cm}
    \begin{figure}[H]
        \centering
        \includegraphics[width=2.4cm]{rgukt_logo.png}
    \end{figure}
    \vspace{0.4cm}
    
    {\fontsize{16}{20}\selectfont \textbf{\underline{CERTIFICATE}}\par}
\end{center}

\vspace{0.5cm}
\noindent This is to certify that the major project report entitled \textbf{``PHYSICS-INFORMED DEEP LEARNING ARCHITECTURES FOR NON-STATIONARY UNDERWATER ACOUSTIC NOISE REDUCTION AND COHERENT TELEMETRY SIGNAL ENHANCEMENT''} is a bona fide record of independent research work carried out by \textbf{KANNAJOSYULA HARSHA VARDHAN (Regd. No. S210313)} under our supervision and guidance in partial fulfillment of the requirements for the award of the degree of \textbf{Bachelor of Technology} in \textbf{Electronics and Communication Engineering} at \textbf{Rajiv Gandhi University of Knowledge Technologies - Srikakulam}, during the academic year 2025--2026.

\vspace{0.4cm}
\noindent The technical algorithms, deep neural network architectures, and experimental telemetry evaluations embodied in this report have been carried out in technical collaboration with the \textbf{Naval Science and Technological Laboratory (NSTL)}, Defence Research and Development Organisation (DRDO), Visakhapatnam, and have not been submitted to any other university or institute for the award of any degree, diploma, or fellowship.

\vspace{2.2cm}
\noindent
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}cc}
    \textbf{Mrs. Y. Ramanamma}, M.Tech, (Ph.D) & \textbf{Mr. T. S. Gagandeep}, M.Tech, (PhD) \\
    \textit{Project Guide \& Assistant Professor} & \textit{Head of the Department \& Assistant Professor} \\
    Department of ECE, RGUKT Srikakulam & Department of ECE, RGUKT Srikakulam \\
\end{tabular*}

\vspace{2.0cm}
\noindent
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}cc}
    \textbf{Ms. Sujatha} \quad \& \quad \textbf{Ms. Radhika} & \textbf{External Examiner} \\
    \textit{External Guides \& Scientists} & \\
    NSTL, DRDO, Visakhapatnam & \\
\end{tabular*}

\clearpage

% -----------------------------------------------------------------------------
% CANDIDATE'S DECLARATION
% -----------------------------------------------------------------------------
\thispagestyle{plain}
\begin{center}
    {\fontsize{16}{20}\selectfont \textbf{\underline{CANDIDATE'S DECLARATION}}\par}
\end{center}

\vspace{1.0cm}
\noindent I, \textbf{Kannajosyula Harsha Vardhan (Regd. No. S210313)}, hereby declare that the major project report entitled \textbf{``PHYSICS-INFORMED DEEP LEARNING ARCHITECTURES FOR NON-STATIONARY UNDERWATER ACOUSTIC NOISE REDUCTION AND COHERENT TELEMETRY SIGNAL ENHANCEMENT''} submitted to the \textbf{Department of Electronics and Communication Engineering, Rajiv Gandhi University of Knowledge Technologies - Srikakulam}, is an authentic record of original research work executed by me under the academic supervision of \textbf{Mrs. Y. Ramanamma}, Assistant Professor, RGUKT Srikakulam, and external technical mentorship of \textbf{Ms. Sujatha} (Scientist 'F') and \textbf{Ms. Radhika} (Scientist 'E'), Naval Science and Technological Laboratory (NSTL-DRDO), Visakhapatnam.

\vspace{0.6cm}
\noindent I further declare that this work has not formed the basis for the award of any degree, diploma, associateship, or other similar title to any candidate of any university. The code implementations, neural network training routines, signal processing algorithms, and experimental evaluations presented herein were completed by me in compliance with defense air-gap operational security and institutional guidelines.

\vspace{2.5cm}
\noindent
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lr}
    \textbf{Place:} Srikakulam & \textbf{Kannajosyula Harsha Vardhan} \\
    \textbf{Date:} 27-November-2026 & (Regd. No. S210313) \\
    & Department of ECE \\
    & RGUKT -- Srikakulam \\
\end{tabular*}

\clearpage

% -----------------------------------------------------------------------------
% ACKNOWLEDGEMENTS
% -----------------------------------------------------------------------------
\thispagestyle{plain}
\begin{center}
    {\fontsize{16}{20}\selectfont \textbf{\underline{ACKNOWLEDGEMENTS}}\par}
\end{center}

\vspace{0.8cm}
\noindent It is with deep gratitude and profound respect that I acknowledge all individuals and institutions whose invaluable mentorship, academic guidance, and organizational support enabled the successful completion of this major research project.

\vspace{0.4cm}
\noindent First and foremost, I express my sincere gratitude to my internal academic supervisor, \textbf{Mrs. Y. Ramanamma}, M.Tech, (Ph.D), Assistant Professor, Department of Electronics and Communication Engineering, Rajiv Gandhi University of Knowledge Technologies - Srikakulam, for her continuous encouragement, insightful suggestions, and rigorous technical oversight throughout this research. Her critical feedback during the mathematical formulation and manuscript drafting phases was indispensable.

\vspace{0.4cm}
\noindent I extend my deepest thanks to \textbf{Mr. T. S. Gagandeep}, M.Tech, (PhD), Assistant Professor and Head of the Department of Electronics and Communication Engineering, RGUKT Srikakulam, for providing exemplary departmental infrastructure, computing facilities, and an inspiring academic atmosphere that facilitated this defense-oriented research.

\vspace{0.4cm}
\noindent I record my profound debt of gratitude to the \textbf{Director, Naval Science and Technological Laboratory (NSTL)}, Defence Research and Development Organisation (DRDO), Visakhapatnam, for granting permission to undertake this advanced naval research project. I am exceptionally grateful to my external project mentors, \textbf{Ms. Sujatha}, Scientist 'F', and \textbf{Ms. Radhika}, Scientist 'E', NSTL-DRDO, for their invaluable domain expertise in underwater acoustic telemetry, guidance on military standard matched filtering algorithms, and provision of operational sea trial datasets. Their practical insights into the physical realities of shallow-water multipath propagation and ambient ocean noise clutter served as the cornerstone of this investigation.

\vspace{0.4cm}
\noindent I also express my sincere thanks to the Hon'ble Director of RGUKT Srikakulam and all faculty members of the Department of Electronics and Communication Engineering for their persistent support. Finally, I owe an immense debt to my parents and family for their unwavering moral support, patience, and sacrifices throughout my academic journey.

\vspace{1.5cm}
\noindent
\begin{flushright}
    \textbf{Kannajosyula Harsha Vardhan} \\
    (Regd. No. S210313) \\
    Department of ECE, RGUKT Srikakulam
\end{flushright}

\clearpage

% -----------------------------------------------------------------------------
% ABSTRACT & KEYWORDS (STRICTLY ONE PAGE)
% -----------------------------------------------------------------------------
\thispagestyle{plain}
\begin{center}
    {\fontsize{16}{20}\selectfont \textbf{\underline{ABSTRACT}}\par}
\end{center}

\vspace{0.3cm}
\noindent Underwater acoustic (UWA) telemetry constitutes the primary wireless communication and tracking modality for naval defense platforms, underwater unmanned vehicles (UUVs), and acoustic homing systems. However, shallow-water operational channels suffer from severe physical impairments: frequency-dependent absorption, complex multipath reverberation from sea surface and seabed boundaries, and colored non-stationary ambient noise (shipping clutter, turbulence, and broadband impulsive snapping shrimp clicks). Conventional signal enhancement techniques, such as spectral subtraction, Wiener filtering, and linear adaptive filtering, either degrade in non-Gaussian noise regimes or introduce severe phase distortion, phase smearing, and musical noise artefacts that severely compromise downstream matched-filter replica cross-correlation. In military naval telemetry, any temporal delay or range-bin distortion directly translates to unacceptable geographic tracking and positioning errors.

\vspace{0.3cm}
\noindent This research presents a physics-informed deep learning framework for robust underwater acoustic telemetry enhancement, specifically designed to process bandpass-sampled Linear Frequency Modulated (LFM) chirp pulses in severe low signal-to-noise ratio (SNR) conditions. We engineer a Configurable 1D U-Net architecture featuring multi-scale convolutional encoders, bottleneck representations, and decoder hierarchies with residual skip connections that preserve microsecond-level acoustic phase fidelity. To resolve the fundamental defense challenge of training deep networks without paired clean ground-truth sea trial recordings, we implement a two-stage hybrid learning methodology: (1) Stage 1: physics-based forward acoustic modeling simulating Doppler shifts, stratified multipath impulse responses, and colored ambient noise for supervised pretraining; and (2) Stage 2: unsupervised in-situ domain adaptation leveraging quiet-interval background energy suppression and acoustic cycle consistency on operational naval sea trials.

\vspace{0.3cm}
\noindent Furthermore, the framework integrates an automatic multi-pulse width identification engine that dynamically adapts across 28~ms, 56~ms, and 113~ms LFM chirp pulses using energy-window profiling, combined with an adaptive reverberation envelope decay tracker that preserves 100\% of the physical acoustic echo tail up to 601~ms without premature gating truncation. Tested across 74 operational sea trial pulse repetition interval (PRI) folders comprising over 5,200 hydrophone recordings from NSTL-DRDO, the proposed architecture achieves an average SNR gain of +20.2~dB to +27.6~dB, suppresses background noise floor variance by over 25~dB, boosts matched-filter correlation peak power by 1.1810$\times$ (+18.10\% to +24.6\%), and guarantees mathematically exact zero range-bin shift ($\Delta\text{Bin} = 0$, $100\%$ temporal alignment) across all candidate pulse widths.

\vspace{0.4cm}
\noindent \textbf{Keywords:} Underwater Acoustic Telemetry, 1D U-Net, Matched Filtering, LFM Chirp, Signal Denoising, Coherent Correlation Boost, Zero Range-Bin Shift, Ocean Reverberation, DRDO-NSTL.

\clearpage

% -----------------------------------------------------------------------------
% TABLE OF CONTENTS, LIST OF FIGURES, LIST OF TABLES
% -----------------------------------------------------------------------------
\tableofcontents
\clearpage

\listoffigures
\clearpage

\listoftables
\clearpage

% -----------------------------------------------------------------------------
% LIST OF ABBREVIATIONS
% -----------------------------------------------------------------------------
\thispagestyle{plain}
\begin{center}
    {\fontsize{16}{20}\selectfont \textbf{\underline{LIST OF ABBREVIATIONS}}\par}
\end{center}

\vspace{0.5cm}
\noindent
\begin{longtable}{ll}
    \toprule
    \textbf{Abbreviation} & \textbf{Expansion / Description} \\
    \midrule
    \endfirsthead
    \toprule
    \textbf{Abbreviation} & \textbf{Expansion / Description} \\
    \midrule
    \endhead
    \bottomrule
    \endfoot
    \textbf{ADC} & Analog-to-Digital Converter \\
    \textbf{AUV} & Autonomous Underwater Vehicle \\
    \textbf{BER} & Bit Error Rate \\
    \textbf{BPF} & Bandpass Filter \\
    \textbf{CIR} & Channel Impulse Response \\
    \textbf{CNN} & Convolutional Neural Network \\
    \textbf{CUDA} & Compute Unified Device Architecture (NVIDIA) \\
    \textbf{DFT} & Discrete Fourier Transform \\
    \textbf{DRDO} & Defence Research and Development Organisation \\
    \textbf{DSP} & Digital Signal Processing \\
    \textbf{DWT} & Discrete Wavelet Transform \\
    \textbf{EMD} & Empirical Mode Decomposition \\
    \textbf{FFT} & Fast Fourier Transform \\
    \textbf{FPGA} & Field Programmable Gate Array \\
    \textbf{GPU} & Graphics Processing Unit \\
    \textbf{IFFT} & Inverse Fast Fourier Transform \\
    \textbf{IIR} & Infinite Impulse Response \\
    \textbf{LFM} & Linear Frequency Modulation (Chirp) \\
    \textbf{LMS} & Least Mean Squares \\
    \textbf{MLP} & Multi-Layer Perceptron \\
    \textbf{MMSE} & Minimum Mean-Square Error \\
    \textbf{MSE} & Mean Squared Error \\
    \textbf{NLMS} & Normalized Least Mean Squares \\
    \textbf{NSTL} & Naval Science and Technological Laboratory \\
    \textbf{PAPR} & Peak-to-Average Power Ratio \\
    \textbf{PG} & Processing Gain \\
    \textbf{PRI} & Pulse Repetition Interval \\
    \textbf{PSD} & Power Spectral Density \\
    \textbf{ReLU} & Rectified Linear Unit \\
    \textbf{RGUKT} & Rajiv Gandhi University of Knowledge Technologies \\
    \textbf{RLS} & Recursive Least Squares \\
    \textbf{RMS} & Root Mean Square \\
    \textbf{ROV} & Remotely Operated Vehicle \\
    \textbf{SI-SNR} & Scale-Invariant Signal-to-Noise Ratio \\
    \textbf{SNR} & Signal-to-Noise Ratio \\
    \textbf{SOFAR} & Sound Fixing and Ranging (Channel) \\
    \textbf{STFT} & Short-Time Fourier Transform \\
    \textbf{SVP} & Sound Velocity Profile \\
    \textbf{TL} & Transmission Loss \\
    \textbf{U-Net} & Encoder-Decoder Convolutional Architecture with Skip Connections \\
    \textbf{UUV} & Unmanned Underwater Vehicle \\
    \textbf{UWA} & Underwater Acoustic \\
    \textbf{WPD} & Wavelet Packet Decomposition \\
\end{longtable}

\clearpage

% -----------------------------------------------------------------------------
% MAIN TEXT BODY (ARABIC NUMBERING)
% -----------------------------------------------------------------------------
\pagenumbering{arabic}
\setcounter{page}{1}
"""
