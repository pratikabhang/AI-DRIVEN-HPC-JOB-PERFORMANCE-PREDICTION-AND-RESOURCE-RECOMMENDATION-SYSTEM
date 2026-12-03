# AI-Driven HPC Job Performance Prediction and Resource Recommendation System

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0F172A,50:1D4ED8,100:06B6D4&height=190&section=header&text=AI%20%2B%20HPC&fontSize=48&fontColor=FFFFFF&fontAlignY=38&desc=Intelligent%20Job%20Analysis%20%7C%20Performance%20Prediction%20%7C%20Resource%20Optimization&descAlignY=62&descSize=14" alt="AI-driven HPC project banner" width="100%">
</p>

<p align="center">
  <strong>Artificial Intelligence | Machine Learning | High-Performance Computing | Slurm | Linux</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Domain-High%20Performance%20Computing-2563EB?style=for-the-badge" alt="HPC">
  <img src="https://img.shields.io/badge/AI-Machine%20Learning-7C3AED?style=for-the-badge" alt="Machine Learning">
  <img src="https://img.shields.io/badge/Workload%20Manager-Slurm-0891B2?style=for-the-badge" alt="Slurm">
  <img src="https://img.shields.io/badge/OS-Ubuntu-E95420?style=for-the-badge&logo=ubuntu&logoColor=white" alt="Ubuntu">
</p>

<p align="center">
  <a href="https://github.com/pratikabhang/AI-DRIVEN-HPC-JOB-PERFORMANCE-PREDICTION-AND-RESOURCE-RECOMMENDATION-SYSTEM">
    <img src="https://img.shields.io/badge/GitHub-Project%20Repository-181717?style=flat&logo=github" alt="GitHub repository">
  </a>
  <a href="https://www.gnu.org/software/bash/">
    <img src="https://img.shields.io/badge/Shell-Bash-4EAA25?style=flat&logo=gnubash&logoColor=white" alt="Bash">
  </a>
  <a href="https://www.python.org/">
    <img src="https://img.shields.io/badge/Language-Python-3776AB?style=flat&logo=python&logoColor=white" alt="Python">
  </a>
</p>

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Introduction](#2-introduction)
3. [Problem Statement](#3-problem-statement)
4. [Project Objectives](#4-project-objectives)
5. [Understanding the HPC Environment](#5-understanding-the-hpc-environment)
6. [Role of Slurm in the Project](#6-role-of-slurm-in-the-project)
7. [Proposed System Architecture](#7-proposed-system-architecture)
8. [System Workflow](#8-system-workflow)
9. [HPC Job Data Collection](#9-hpc-job-data-collection)
10. [Data Preprocessing and Feature Engineering](#10-data-preprocessing-and-feature-engineering)
11. [Machine Learning Approach](#11-machine-learning-approach)
12. [Job Performance Prediction](#12-job-performance-prediction)
13. [Intelligent Resource Recommendation](#13-intelligent-resource-recommendation)
14. [Evaluation Metrics](#14-evaluation-metrics)
15. [Technology Stack](#15-technology-stack)
16. [Ubuntu and Bash Environment](#16-ubuntu-and-bash-environment)
17. [Slurm Job Submission Example](#17-slurm-job-submission-example)
18. [Expected Results](#18-expected-results)
19. [Challenges and Considerations](#19-challenges-and-considerations)
20. [Future Enhancements](#20-future-enhancements)
21. [Installation and Setup](#21-installation-and-setup)
22. [Project Structure](#22-project-structure)
23. [References and Documentation](#23-references-and-documentation)
24. [Author](#24-author)

---

## 1. Project Overview

The **AI-Driven HPC Job Performance Prediction and Resource Recommendation System** is an academic project that explores the use of Artificial Intelligence and Machine Learning to analyze High-Performance Computing workloads.

The proposed system uses historical HPC job information, workload characteristics, and resource utilization metrics to estimate job performance and recommend suitable resource configurations.

It focuses on connecting three important areas:

- **High-Performance Computing:** Understanding computational workloads, clusters, job execution, and resource allocation.
- **Workload Management:** Using Slurm to submit, schedule, monitor, and retrieve information about HPC jobs.
- **Artificial Intelligence:** Applying machine-learning techniques to analyze job characteristics, predict execution performance, and support resource-planning decisions.

The system is intended to help users make better-informed decisions when selecting CPU cores, memory, execution time limits, and other job parameters.

### Project at a Glance

| Component | Description |
|---|---|
| Project Domain | Artificial Intelligence and High-Performance Computing |
| Primary Objective | HPC job performance prediction and resource recommendation |
| Operating System | Ubuntu Linux |
| Shell Environment | Bash |
| Workload Manager | Slurm |
| Programming Language | Python |
| Data Processing | Pandas and NumPy |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib and Seaborn |
| Version Control | Git and GitHub |

---

## 2. Introduction

High-Performance Computing systems are designed to execute computationally intensive workloads using multiple processors, compute nodes, memory resources, and parallel processing techniques.

These systems are commonly used in scientific simulations, engineering applications, numerical computations, weather forecasting, artificial intelligence, and large-scale data processing.

An HPC cluster generally consists of multiple interconnected computing nodes. Users submit computational jobs to a workload manager, which allocates available resources and manages job execution.

However, selecting appropriate resources for an HPC job is not always straightforward.

For example:

- Allocating too few CPU cores may increase execution time.
- Requesting excessive memory may result in inefficient resource utilization.
- Incorrect execution-time estimates may lead to job timeouts or unnecessary reservations.
- Different workloads may behave differently even when they receive similar resource allocations.

The proposed project investigates whether historical job execution data and machine-learning models can help estimate performance and recommend more appropriate resource configurations.

The system aims to transform historical HPC job information into useful predictions and actionable resource-planning suggestions.

---

## 3. Problem Statement

Efficient resource allocation is an important challenge in High-Performance Computing environments.

HPC users generally specify resource requirements before submitting jobs. These requirements may include:

- Number of CPU cores or tasks.
- Number of compute nodes.
- Memory allocation.
- Execution-time limit.
- GPU requirements, where applicable.
- Partition or queue selection.

In many situations, resource requirements are estimated manually using previous experience or trial-and-error experimentation.

This can result in two major problems.

### 3.1 Under-Allocation

Under-allocation occurs when a job receives fewer resources than it needs.

Possible consequences include:

- Longer execution time.
- Insufficient memory.
- Poor performance.
- Job failure.
- Execution-time limit exceeded.

### 3.2 Over-Allocation

Over-allocation occurs when a job requests substantially more resources than its workload requires.

Possible consequences include:

- Unused CPU capacity.
- Excessive memory reservations.
- Reduced resource availability for other jobs.
- Longer scheduling delays in resource-constrained environments.
- Inefficient cluster utilization.

### 3.3 Proposed Solution

The proposed system uses historical job information and machine-learning techniques to estimate job execution characteristics and recommend suitable resource configurations.

Rather than relying entirely on manual estimates, the system aims to provide data-driven suggestions based on previously observed workload behaviour.

---

## 4. Project Objectives

The major objectives of this project are:

1. Understand HPC cluster architecture and workload execution.
2. Study Slurm workload management and job scheduling.
3. Collect and analyze historical HPC job execution information.
4. Identify important workload and resource-allocation features.
5. Perform data cleaning, preprocessing, and exploratory data analysis.
6. Develop machine-learning models for job performance prediction.
7. Estimate execution time and resource requirements using historical data.
8. Investigate suitable CPU and memory recommendation strategies.
9. Evaluate model accuracy using appropriate performance metrics.
10. Analyze the relationship between resource allocation and job execution behaviour.
11. Explore methods to improve resource utilization and workload planning.
12. Develop a foundation for future intelligent HPC scheduling research.

---

## 5. Understanding the HPC Environment

### 5.1 What is High-Performance Computing?

High-Performance Computing is the use of powerful computing systems to solve complex computational problems efficiently.

An HPC environment typically uses multiple compute nodes connected through a high-speed network.

Each node may contain:

- Multiple CPU cores.
- Main memory (RAM).
- Local or shared storage.
- Network interfaces.
- GPUs or other accelerators, where available.

HPC systems execute workloads using parallel and distributed computing techniques.

### 5.2 What is an HPC Cluster?

An HPC cluster is a collection of interconnected computers that work together to execute computational workloads.

A typical cluster includes:

| Component | Responsibility |
|---|---|
| Login Node | User access, compilation, and job submission |
| Compute Nodes | Execution of computational workloads |
| Scheduler | Job scheduling and resource allocation |
| Shared Storage | Storage of datasets, executables, and output files |
| Network Infrastructure | Communication between nodes |
| Accounting System | Records job execution and resource usage |

### 5.3 HPC Job Lifecycle

A typical HPC job passes through the following stages:

1. The user prepares a program and job submission script.
2. The user submits the job to the scheduler.
3. The scheduler evaluates resource requirements and availability.
4. The job enters the scheduling queue if resources are not immediately available.
5. Resources are allocated when scheduling conditions are satisfied.
6. The job executes on the allocated compute nodes.
7. Execution information and accounting records are generated.
8. The user retrieves the output and analyzes the results.

Understanding this lifecycle is important because the proposed system uses historical job information to learn workload behaviour.

---

## 6. Role of Slurm in the Project

**Slurm (Simple Linux Utility for Resource Management)** is an open-source workload manager and job scheduler commonly used in Linux-based HPC clusters.

Slurm is responsible for resource allocation, job scheduling, and workload execution management.

In this project, Slurm acts as the primary source of job information when Slurm accounting data is available.

### 6.1 Important Slurm Commands

| Command | Purpose |
|---|---|
| `sbatch` | Submit a batch job |
| `squeue` | Display queued and running jobs |
| `sinfo` | Display cluster and partition information |
| `sacct` | Retrieve historical job accounting information |
| `sstat` | Display resource usage for running jobs |
| `srun` | Launch job steps and parallel tasks |
| `scancel` | Cancel a job |
| `scontrol` | Inspect or manage job and cluster information |

### 6.2 How Slurm Supports This Project

The proposed system can use Slurm information for:

- Retrieving job IDs and job states.
- Identifying requested CPU resources.
- Examining allocated nodes and CPUs.
- Retrieving job execution duration.
- Analyzing recorded memory usage.
- Studying completed and failed jobs.
- Understanding differences between requested and consumed resources.

For historical analysis, the `sacct` command is particularly useful.

Example:

```bash
sacct -j JOB_ID --format=JobID,JobName,State,Elapsed,AllocCPUS,ReqMem,MaxRSS,ExitCode
```

The availability and meaning of individual accounting fields depend on the Slurm version, cluster configuration, and accounting plugins.

### 6.3 Why Slurm Matters

Slurm provides the connection between the HPC execution environment and the proposed machine-learning analysis.

The conceptual relationship is:

```text
HPC Workload
     |
     v
Slurm Job Submission
     |
     v
Job Scheduling and Execution
     |
     v
Job Accounting Information
     |
     v
Machine Learning Analysis
     |
     v
Performance Prediction
     |
     v
Resource Recommendation
```

**Important:** The proposed ML system analyzes job information and generates recommendations. It does not automatically change Slurm scheduling policies or submit jobs unless such integration is explicitly implemented and authorized.

---

## 7. Proposed System Architecture

The proposed architecture consists of six major components.

### 7.1 Job Data Collection Layer

Collects historical job information from Slurm accounting records, CSV files, or other authorized sources.

Potential information includes:

- Job ID.
- Job name.
- Job state.
- Requested CPU resources.
- Allocated CPU resources.
- Requested memory.
- Recorded memory usage.
- Execution duration.
- Number of nodes.
- Exit status.

### 7.2 Data Processing Layer

Processes collected information before machine-learning training.

Responsibilities include:

- Removing duplicate records.
- Handling missing values.
- Correcting data types.
- Converting execution times into numerical values.
- Identifying invalid or inconsistent records.
- Preparing model-ready datasets.

### 7.3 Feature Engineering Layer

Extracts meaningful information from job records.

Examples include:

- Requested CPU cores.
- Allocated CPU cores.
- Memory requested.
- Maximum recorded resident memory.
- Number of nodes.
- Requested time limit.
- Actual execution duration.
- CPU time.
- Job category or workload type.

### 7.4 Machine Learning Layer

Uses historical workload information to train predictive models.

Potential tasks include:

- Execution-time prediction.
- Memory-usage prediction.
- CPU resource requirement estimation.
- Workload classification.

### 7.5 Recommendation Layer

Uses prediction results and workload constraints to suggest suitable resource configurations.

Possible recommendations include:

- CPU core allocation.
- Memory allocation.
- Execution-time limit.
- Alternative resource configurations.

### 7.6 Evaluation and Visualization Layer

Presents prediction results and recommendation information through reports, tables, or visualizations.

Potential outputs include:

- Actual versus predicted execution time.
- Actual versus predicted memory consumption.
- Model evaluation metrics.
- Resource utilization comparisons.
- Recommendation summaries.

---

## 8. System Workflow

The proposed workflow follows a data-driven approach.

```text
                 HPC CLUSTER
                      |
                      v
                SLURM WORKLOAD
                      |
                      v
              HISTORICAL JOB DATA
                      |
                      v
             DATA COLLECTION
                      |
                      v
             DATA PREPROCESSING
                      |
                      v
             FEATURE ENGINEERING
                      |
                      v
              EXPLORATORY DATA
                  ANALYSIS
                      |
                      v
             MACHINE LEARNING
                  TRAINING
                      |
                      v
             PERFORMANCE MODEL
                      |
                      v
             JOB PERFORMANCE
                 PREDICTION
                      |
                      v
             RESOURCE ANALYSIS
                      |
                      v
            RECOMMENDATION ENGINE
                      |
                      v
              EVALUATION AND
                VISUALIZATION
```

### Workflow Explanation

| Stage | Description |
|---|---|
| 1. Job Collection | Retrieve historical job information from Slurm accounting records. |
| 2. Preprocessing | Clean and validate the collected data. |
| 3. Feature Engineering | Identify relevant workload and resource characteristics. |
| 4. Data Analysis | Explore patterns and relationships in the dataset. |
| 5. Model Training | Train suitable machine-learning algorithms. |
| 6. Prediction | Estimate job execution performance and resource requirements. |
| 7. Recommendation | Generate resource suggestions subject to cluster constraints. |
| 8. Evaluation | Compare predictions and recommendations with observed results. |

---

## 9. HPC Job Data Collection

Data collection is one of the most important components of this project.

The quality and availability of historical job records directly affect the reliability of machine-learning predictions.

### 9.1 Potential Data Sources

The system may use:

- Slurm accounting information.
- Slurm job execution records.
- Authorized cluster monitoring data.
- Historical CSV datasets.
- Experimental job execution results.

### 9.2 Potential Job Features

| Feature | Description | Possible Source |
|---|---|---|
| `JobID` | Unique job identifier | Slurm |
| `JobName` | Job name | Slurm |
| `State` | Final or current job state | Slurm |
| `ReqCPUS` | Requested CPU count | Slurm accounting |
| `AllocCPUS` | Allocated CPU count | Slurm accounting |
| `ReqMem` | Requested memory | Slurm accounting |
| `MaxRSS` | Maximum recorded resident memory | Slurm accounting |
| `Elapsed` | Actual execution duration | Slurm accounting |
| `NNodes` | Number of allocated nodes | Slurm accounting |
| `CPUTime` | CPU time consumed | Slurm accounting |
| `ExitCode` | Job exit information | Slurm accounting |
| `Partition` | Slurm partition | Slurm accounting |

Not every field is guaranteed to be available. For example, memory metrics depend on the cluster's accounting configuration.

### 9.3 Example Data Collection Command

```bash
sacct --starttime=2026-01-01 \
      --format=JobID,JobName,State,Elapsed,AllocCPUS,ReqMem,MaxRSS,ExitCode \
      --parsable2 \
      > hpc_job_history.txt
```

The date range is an example. Use the actual period for which your cluster provides authorized accounting data.

### 9.4 Data Privacy and Access

HPC accounting information may contain user names, account identifiers, job names, and other sensitive operational details.

The project should:

- Use authorized datasets.
- Remove personally identifiable information where unnecessary.
- Avoid publishing private cluster records.
- Follow cluster administrator policies.
- Store research datasets securely.

---

## 10. Data Preprocessing and Feature Engineering

Raw HPC job records are not necessarily suitable for direct machine-learning training.

Preprocessing transforms the collected information into a consistent and usable dataset.

### 10.1 Data Cleaning

Typical operations include:

- Removing duplicate records.
- Handling missing values.
- Identifying invalid numerical values.
- Removing incomplete or unsuitable observations.
- Checking inconsistent resource units.
- Separating unsuccessful jobs where appropriate.

### 10.2 Data Transformation

Examples of useful transformations include:

- Converting elapsed time into seconds.
- Converting memory values into a common unit.
- Converting categorical job states into numerical representations.
- Normalizing or scaling numerical features where required.

### 10.3 Feature Engineering

Feature engineering identifies useful relationships between job characteristics.

Potential derived features include:

| Feature | Description |
|---|---|
| `CPU_Allocation_Ratio` | Allocated CPUs relative to requested CPUs |
| `Memory_Usage_Ratio` | Recorded memory usage relative to requested memory |
| `CPU_Time_Seconds` | CPU time represented in seconds |
| `Execution_Time_Seconds` | Elapsed execution time in seconds |
| `Node_Count` | Number of allocated compute nodes |
| `Requested_Resources` | Combined requested CPU and memory information |

These derived features should be calculated only when the required source fields are available and valid.

### 10.4 Exploratory Data Analysis

Exploratory Data Analysis (EDA) helps identify patterns and relationships in HPC workloads.

Possible analyses include:

- Distribution of job execution times.
- CPU allocation patterns.
- Memory usage distributions.
- Job completion and failure rates.
- Relationship between CPU allocation and execution time.
- Relationship between memory requests and actual memory consumption.
- Differences between workload categories.

Potential visualization tools:

- Matplotlib.
- Seaborn.
- Pandas plotting.

---

## 11. Machine Learning Approach

Machine learning is used to identify patterns in historical job information and estimate the performance of future workloads.

The selection of an algorithm depends on the dataset size, feature characteristics, prediction target, and evaluation results.

### 11.1 Supervised Learning

Supervised learning uses historical records containing input features and known target values.

For example:

**Input features:**

- Requested CPU cores.
- Requested memory.
- Number of nodes.
- Workload category.
- Historical execution characteristics.

**Target variable:**

- Actual execution time.

A regression model can learn relationships between the input features and execution time.

### 11.2 Candidate Machine Learning Algorithms

| Algorithm | Application |
|---|---|
| Linear Regression | Establishing a simple performance baseline |
| Decision Tree Regressor | Learning non-linear resource-performance relationships |
| Random Forest Regressor | Predicting execution time or memory usage |
| Gradient Boosting | Improving prediction performance on structured data |
| Support Vector Regression | Regression with suitable feature scaling and datasets |

These are candidate algorithms, not a claim that every model has been implemented.

### 11.3 Model Training Process

1. Load the processed dataset.
2. Select relevant input features.
3. Define the prediction target.
4. Divide the data into training and testing sets.
5. Train the selected regression model.
6. Generate predictions on unseen test data.
7. Calculate evaluation metrics.
8. Compare candidate models.
9. Select a model based on validation performance and practical suitability.

### 11.4 Avoiding Data Leakage

Care must be taken to prevent information from the target job's future execution from entering its prediction features.

For example, actual elapsed time and final memory consumption should not be used as input features when predicting those same values before job execution.

Where jobs are time-dependent, chronological training and testing splits can provide a more realistic evaluation of predictions for future workloads.

---

## 12. Job Performance Prediction

The prediction component estimates the expected behaviour of a job based on its available characteristics.

### 12.1 Execution-Time Prediction

The model estimates how long a job may take to execute.

Example:

```text
Input:
  CPU cores requested: 8
  Memory requested: 16 GB
  Number of nodes: 1
  Workload category: Computational

Output:
  Predicted execution time: Model-generated estimate
```

The example illustrates the input/output concept. It does not represent an actual model result.

### 12.2 Memory-Usage Prediction

A separate model or prediction target may estimate the memory required by a workload.

This can help compare requested memory with expected memory consumption.

### 12.3 CPU Resource Analysis

Historical CPU allocation and consumption information can be analyzed to identify possible over-allocation or under-allocation.

However, CPU utilization and CPU time are different measurements. The system should not treat them as interchangeable.

### 12.4 Workload Classification

As an optional extension, workloads may be grouped into categories such as:

- CPU-intensive.
- Memory-intensive.
- I/O-intensive.
- Parallel workloads.
- GPU-enabled workloads.

Workload categories should be defined using actual available measurements or documented job characteristics.

---

## 13. Intelligent Resource Recommendation

The recommendation engine converts prediction results into practical resource-planning suggestions.

### 13.1 CPU Recommendation

The system can compare requested CPU resources with historical requirements and predicted workload behaviour.

Possible output:

```text
Requested CPU cores: 16
Suggested CPU cores: Model-generated recommendation
Reason: Based on historical workload analysis
```

### 13.2 Memory Recommendation

The system can compare requested memory with predicted memory requirements.

Possible considerations:

- Historical maximum memory usage.
- Workload type.
- Memory consumption patterns.
- Safety margins.
- Cluster memory limits.

A suitable safety margin is important because a prediction is an estimate, not a guarantee.

### 13.3 Execution-Time Recommendation

Predicted execution time can be used to suggest a reasonable job time limit.

The recommended limit should include an appropriate buffer to account for workload variation.

### 13.4 Recommendation Strategy

A practical recommendation process may follow these steps:

1. Receive the workload's requested resources.
2. Extract the relevant workload characteristics.
3. Generate execution-time and memory predictions.
4. Compare predictions with requested resources.
5. Apply configured safety margins.
6. Check cluster and partition constraints.
7. Generate a recommendation with an explanation.
8. Allow the user to review the recommendation before job submission.

### 13.5 Example Recommendation Format

| Parameter | User Request | System Suggestion |
|---|---:|---|
| CPU cores | 16 | Model-generated value |
| Memory | 32 GB | Model-generated value |
| Time limit | 2 hours | Model-generated value |
| Reason | User estimate | Historical workload analysis |

The actual suggested values must come from the implemented prediction and recommendation logic.

**Important:** A recommendation should never exceed the cluster's permitted resource limits. It should not be applied automatically without validation and appropriate authorization.

---

## 14. Evaluation Metrics

Model evaluation is necessary to understand how accurately the system predicts HPC job performance.

### 14.1 Mean Absolute Error (MAE)

MAE measures the average absolute difference between actual and predicted values.

\[
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
\]

A lower MAE indicates smaller average prediction errors.

### 14.2 Root Mean Squared Error (RMSE)

RMSE penalizes larger prediction errors more strongly.

\[
RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
\]

### 14.3 Coefficient of Determination (R²)

R² measures how much of the variation in the target variable is explained by a regression model.

\[
R^2 = 1-\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}{\sum_{i=1}^{n}(y_i-\bar{y})^2}
\]

### 14.4 Resource Utilization Metrics

Additional analysis may include:

- CPU allocation compared with observed CPU usage.
- Requested memory compared with recorded memory usage.
- Resource waste or unused allocation.
- Job completion and failure rates.
- Execution-time estimation error.

### 14.5 Recommendation Evaluation

Recommendation quality should be assessed using practical workload constraints.

Potential evaluation questions:

- Does the suggested memory allocation satisfy the workload's actual requirements?
- Does the suggested CPU configuration preserve acceptable performance?
- Does the time limit provide sufficient execution margin?
- Does the recommendation reduce unnecessary resource reservations?
- Does the recommendation generalize to unseen workloads?

Prediction accuracy alone is not sufficient to prove that a resource recommendation is useful.

---

## 15. Technology Stack

The following technologies describe the proposed project environment and relevant implementation tools.

### 15.1 Operating System

| Technology | Purpose |
|---|---|
| Ubuntu Linux | Project development and execution environment |
| Linux Command Line | System interaction and administration |
| Bash Shell | Automation and job-management scripts |
| SSH | Remote access to authorized HPC systems |

### 15.2 HPC Workload Management

| Technology | Purpose |
|---|---|
| Slurm | Workload management and job scheduling |
| `sbatch` | Batch job submission |
| `squeue` | Job queue monitoring |
| `sacct` | Historical job accounting |
| `sinfo` | Cluster and partition information |
| `sstat` | Running-job resource statistics |
| `srun` | Job-step execution |

### 15.3 Programming and Data Processing

| Technology | Purpose |
|---|---|
| Python 3 | Main programming language |
| Pandas | Data cleaning and tabular data processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine-learning models and evaluation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Joblib | Model serialization and loading |

### 15.4 Development and Experimentation

| Technology | Purpose |
|---|---|
| Git | Version control |
| GitHub | Source-code hosting |
| VS Code | Code editing |
| Jupyter Notebook | Exploratory analysis and experimentation |
| Linux utilities | File processing and system inspection |

### 15.5 Optional Future Technologies

| Technology | Potential Application |
|---|---|
| FastAPI | Prediction service or REST API |
| Streamlit | Interactive recommendation dashboard |
| MLflow | Experiment and model tracking |
| Docker or Apptainer | Reproducible application environments |
| PostgreSQL | Structured storage of job and prediction records |
| Prometheus and Grafana | System and workload monitoring |

*The optional technologies are possible extensions. They should only be described as implemented after they are actually integrated into the project.*

---

## 16. Ubuntu and Bash Environment

Ubuntu and Bash are important parts of the project's working environment.

### 16.1 Ubuntu Linux

Ubuntu provides a Linux environment suitable for Python development, command-line operations, data processing, and HPC-related tools.

Relevant activities include:

- Managing project directories and files.
- Installing Python packages.
- Running Python programs.
- Working with SSH connections.
- Using Linux utilities.
- Interacting with Slurm commands on an authorized cluster.

### 16.2 Bash Shell Scripting

Bash can automate repetitive tasks and connect different project components.

Potential automation tasks include:

- Executing data collection commands.
- Running job submission scripts.
- Organizing Slurm output files.
- Executing Python preprocessing scripts.
- Running model training scripts.
- Collecting experiment results.

### 16.3 Example Bash Workflow

```bash
#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="$HOME/hpc-ai-project"

cd "$PROJECT_DIR"

echo "Starting HPC job data collection..."

sacct --starttime=2026-01-01 \
      --format=JobID,JobName,State,Elapsed,AllocCPUS,ReqMem,MaxRSS \
      --parsable2 \
      > data/hpc_job_history.txt

echo "Starting data preprocessing..."

python3 src/preprocess.py

echo "Running performance prediction..."

python3 src/predict.py

echo "Workflow completed."
```

This is an illustrative automation script. It assumes that the directories, Python scripts, Slurm accounting access, and required dependencies have been configured.

---

## 17. Slurm Job Submission Example

The following example demonstrates how a computational program can be submitted to a Slurm-managed HPC environment.

### Example: `job_submission.sh`

```bash
#!/bin/bash

#SBATCH --job-name=hpc_prediction
#SBATCH --output=logs/job_%j.out
#SBATCH --error=logs/job_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00

echo "Job ID: $SLURM_JOB_ID"
echo "Running on: $(hostname)"
echo "Allocated CPUs: $SLURM_CPUS_PER_TASK"

python3 src/train_model.py

echo "Job execution completed."
```

### Submit the Job

```bash
sbatch job_submission.sh
```

### Monitor the Job

```bash
squeue -u "$USER"
```

### Check Job Accounting

```bash
sacct -j JOB_ID \
      --format=JobID,State,Elapsed,AllocCPUS,ReqMem,MaxRSS,ExitCode
```

### Inspect Output

```bash
cat logs/job_JOB_ID.out
```

Replace `JOB_ID` with the actual Slurm job ID.

The example requests a single-node job with four CPUs and 8 GB of memory. Actual resource requests must be adapted to the cluster configuration and the program being executed.

---

## 18. Expected Results

The project aims to demonstrate how machine-learning analysis can support HPC workload understanding and resource planning.

Potential results include:

- A structured dataset of historical HPC job records.
- Analysis of CPU, memory, and execution-time characteristics.
- A trained machine-learning model for job performance prediction.
- Estimated memory requirements for suitable workloads.
- Resource recommendation reports.
- Actual-versus-predicted performance comparisons.
- Visualizations of workload behaviour and model performance.
- An evaluation of recommendation quality.

These are intended project outcomes. Actual results, model accuracy, and resource-efficiency improvements must be established through implementation and experimentation.

---

## 19. Challenges and Considerations

### 19.1 Data Availability

Historical job information may not contain every required feature.

**Consideration:** Verify Slurm accounting configuration and identify available fields before selecting prediction targets.

### 19.2 Missing and Inconsistent Values

Different jobs may produce incomplete or inconsistent resource records.

**Consideration:** Apply systematic data validation, cleaning, and unit conversion.

### 19.3 Workload Diversity

Different workloads may have very different CPU, memory, and I/O requirements.

**Consideration:** Investigate workload classification and evaluate model performance across different job categories.

### 19.4 Prediction Reliability

A model trained on historical jobs may not accurately predict unfamiliar workloads.

**Consideration:** Use appropriate validation strategies and test on unseen jobs.

### 19.5 Resource Constraints

Recommendations must respect available cluster resources, partition limits, and scheduler policies.

**Consideration:** Apply resource constraints and safety margins before presenting recommendations.

### 19.6 Data Leakage

Using information that becomes available only after job completion can produce unrealistic predictions.

**Consideration:** Separate pre-submission input features from post-execution measurements.

### 19.7 Cluster Configuration

Slurm installations may differ in accounting, available partitions, resource definitions, and permissions.

**Consideration:** Make the collection process configurable rather than assuming every cluster exposes the same information.

---

## 20. Future Enhancements

Potential future improvements include:

1. Integration with additional Slurm accounting fields.
2. Comparison of multiple regression algorithms.
3. Workload classification using historical execution characteristics.
4. CPU, memory, and execution-time prediction models.
5. Confidence intervals or prediction ranges for resource estimates.
6. Adaptive resource recommendations.
7. Integration with Slurm REST APIs, where available and authorized.
8. A web-based dashboard using Streamlit or FastAPI.
9. Model tracking and experiment management using MLflow.
10. Testing across different workloads and HPC environments.
11. Investigation of GPU resource prediction.
12. Evaluation of recommendation strategies under realistic cluster constraints.

A future version could investigate integration with job submission workflows, while keeping users and cluster administrators in control of final resource requests.

---

## 21. Installation and Setup

### 21.1 Clone the Repository

```bash
git clone https://github.com/pratikabhang/AI-DRIVEN-HPC-JOB-PERFORMANCE-PREDICTION-AND-RESOURCE-RECOMMENDATION-SYSTEM.git

cd AI-DRIVEN-HPC-JOB-PERFORMANCE-PREDICTION-AND-RESOURCE-RECOMMENDATION-SYSTEM
```

### 21.2 Verify Python

```bash
python3 --version
```

### 21.3 Create a Virtual Environment

```bash
python3 -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

### 21.4 Install Python Dependencies

If a `requirements.txt` file is available:

```bash
pip install -r requirements.txt
```

For an initial experimental environment, potential packages include:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn joblib jupyter
```

### 21.5 Verify Slurm Availability

On an HPC system with Slurm client tools installed:

```bash
sbatch --version
squeue --version
sacct --version
```

These commands verify client-tool availability, not that the current machine is connected to a functioning Slurm cluster.

### 21.6 Run the Project

Run the implemented scripts according to the repository's actual structure and instructions.

Example:

```bash
python3 src/preprocess.py
python3 src/train_model.py
python3 src/predict.py
```

The example script paths are illustrative and should be updated to match the actual project files.

---

## 22. Project Structure

A possible modular structure for the project is:

```text
AI-DRIVEN-HPC-JOB-PERFORMANCE-PREDICTION/
│
├── data/
│   ├── raw/
│   │   └── hpc_job_history.csv
│   └── processed/
│       └── processed_jobs.csv
│
├── notebooks/
│   └── exploratory_data_analysis.ipynb
│
├── src/
│   ├── data_collection.py
│   ├── preprocess.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── predict.py
│   ├── resource_recommendation.py
│   └── evaluation.py
│
├── scripts/
│   ├── collect_slurm_data.sh
│   └── run_pipeline.sh
│
├── slurm/
│   └── job_submission.sh
│
├── models/
│   └── .gitkeep
│
├── results/
│   └── .gitkeep
│
├── logs/
│   └── .gitkeep
│
├── requirements.txt
├── .gitignore
└── README.md
```

This is a suggested organization for a modular implementation, not a verified description of the current repository contents.

---

## 23. References and Documentation

The following official documentation and technical resources are useful for understanding the technologies involved.

### HPC and Slurm

- [Slurm Workload Manager](https://slurm.schedmd.com/documentation.html)
- [Slurm Quick Start User Guide](https://slurm.schedmd.com/quickstart.html)
- [Slurm `sbatch` Documentation](https://slurm.schedmd.com/sbatch.html)
- [Slurm `squeue` Documentation](https://slurm.schedmd.com/squeue.html)
- [Slurm `sacct` Documentation](https://slurm.schedmd.com/sacct.html)

### Linux and Bash

- [Ubuntu Server Documentation](https://ubuntu.com/server/docs/)
- [GNU Bash Reference Manual](https://www.gnu.org/software/bash/manual/)
- [Linux Kernel Documentation](https://docs.kernel.org/)

### Python and Data Science

- [Python Documentation](https://docs.python.org/3/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [NumPy Documentation](https://numpy.org/doc/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)
- [Seaborn Documentation](https://seaborn.pydata.org/)

### Parallel Computing

- [OpenMP Specifications](https://www.openmp.org/specifications/)
- [MPI Forum](https://www.mpi-forum.org/)

### Development Tools

- [Git Documentation](https://git-scm.com/doc)
- [Visual Studio Code Documentation](https://code.visualstudio.com/docs)
- [Jupyter Documentation](https://docs.jupyter.org/)

---

## 24. Author

**Pratik Abhang**

Computer Engineer | HPC and AI Learner | Programming Enthusiast

[![GitHub](https://img.shields.io/badge/GitHub-pratikabhang-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/pratikabhang)

**Project Repository:**

[AI-Driven HPC Job Performance Prediction and Resource Recommendation System](https://github.com/pratikabhang/AI-DRIVEN-HPC-JOB-PERFORMANCE-PREDICTION-AND-RESOURCE-RECOMMENDATION-SYSTEM)

---

<p align="center">

  **Learn • Analyze • Predict • Optimize**

  *Applying Artificial Intelligence to understand HPC workloads and support intelligent resource planning.*

</p>

![Footer](https://capsule-render.vercel.app/api?type=waving&color=0:0F172A,50:1D4ED8,100:06B6D4&height=100&section=footer)