# AI-Driven HPC Job Performance Prediction and Intelligent Resource Recommendation System

\<p align="center">
&#x20; \<img src="[https://capsule-render.vercel.app/api?type=waving&color=0:0F172A,45:1D4ED8,100:06B6D4&height=220&section=header&text=AI%20Driven%20HPC&fontSize=46&fontColor=FFFFFF&fontAlignY=38&desc=Job%20Performance%20Prediction%20%7C%20Intelligent%20Resource%20Optimization&descAlignY=60&descSize=15](https://capsule-render.vercel.app/api?type=waving\&color=0:0F172A,45:1D4ED8,100:06B6D4\&height=220\&section=header\&text=AI%20Driven%20HPC\&fontSize=46\&fontColor=FFFFFF\&fontAlignY=38\&desc=Job%20Performance%20Prediction%20%7C%20Intelligent%20Resource%20Optimization\&descAlignY=60\&descSize=15)" width="100%" alt="AI-driven HPC project banner">
\</p>

\<p align="center">
&#x20; \<strong>Artificial Intelligence | Machine Learning | High-Performance Computing | Parallel Computing | Resource Optimization\</strong>
\</p>

\<p align="center">
&#x20; \<img src="[https://img.shields.io/badge/OS-Ubuntu-E95420?style=for-the-badge&logo=ubuntu&logoColor=white](https://img.shields.io/badge/OS-Ubuntu-E95420?style=for-the-badge\&logo=ubuntu\&logoColor=white)" alt="Ubuntu">
&#x20; \<img src="[https://img.shields.io/badge/HPC-Slurm-0891B2?style=for-the-badge](https://img.shields.io/badge/HPC-Slurm-0891B2?style=for-the-badge)" alt="Slurm">
&#x20; \<img src="[https://img.shields.io/badge/Language-Python-3776AB?style=for-the-badge&logo=python&logoColor=white](https://img.shields.io/badge/Language-Python-3776AB?style=for-the-badge\&logo=python\&logoColor=white)" alt="Python">
&#x20; \<img src="[https://img.shields.io/badge/Parallel-OpenMP%20%7C%20MPI-0EA5E9?style=for-the-badge](https://img.shields.io/badge/Parallel-OpenMP%20%7C%20MPI-0EA5E9?style=for-the-badge)" alt="Parallel computing">
&#x20; \<img src="[https://img.shields.io/badge/AI-Machine%20Learning-8B5CF6?style=for-the-badge](https://img.shields.io/badge/AI-Machine%20Learning-8B5CF6?style=for-the-badge)" alt="Machine learning">
&#x20; \<img src="[https://img.shields.io/badge/GPU-CUDA-76B900?style=for-the-badge&logo=nvidia&logoColor=white](https://img.shields.io/badge/GPU-CUDA-76B900?style=for-the-badge\&logo=nvidia\&logoColor=white)" alt="CUDA">
\</p>

\<p align="center">
&#x20; \<a href="[https://github.com/pratikabhang/AI-DRIVEN-HPC-JOB-PERFORMANCE-PREDICTION-AND-RESOURCE-RECOMMENDATION-SYSTEM](https://github.com/pratikabhang/AI-DRIVEN-HPC-JOB-PERFORMANCE-PREDICTION-AND-RESOURCE-RECOMMENDATION-SYSTEM)">
&#x20;   \<img src="[https://img.shields.io/badge/GitHub-Project%20Repository-181717?style=flat&logo=github](https://img.shields.io/badge/GitHub-Project%20Repository-181717?style=flat\&logo=github)" alt="GitHub repository">
&#x20; \</a>
&#x20; \<a href="[https://slurm.schedmd.com/](https://slurm.schedmd.com/)">
&#x20;   \<img src="[https://img.shields.io/badge/Workload%20Manager-Slurm-0891B2?style=flat](https://img.shields.io/badge/Workload%20Manager-Slurm-0891B2?style=flat)" alt="Slurm">
&#x20; \</a>
&#x20; \<a href="[https://scikit-learn.org/](https://scikit-learn.org/)">
&#x20;   \<img src="[https://img.shields.io/badge/ML-Scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white](https://img.shields.io/badge/ML-Scikit--learn-F7931E?style=flat\&logo=scikitlearn\&logoColor=white)" alt="Scikit-learn">
&#x20; \</a>
\</p>

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Introduction](#2-introduction)
3. [Detailed Problem Statement](#3-detailed-problem-statement)
4. [Motivation](#4-motivation)
5. [Project Objectives](#5-project-objectives)
6. [Project Scope](#6-project-scope)
7. [HPC Fundamentals](#7-hpc-fundamentals)
8. [Slurm Workload Management](#8-slurm-workload-management)
9. [Proposed System](#9-proposed-system)
10. [System Architecture](#10-system-architecture)
11. [End-to-End System Workflow](#11-end-to-end-system-workflow)
12. [HPC Job Data Collection](#12-hpc-job-data-collection)
13. [Data Preprocessing](#13-data-preprocessing)
14. [Feature Engineering and Data Analysis](#14-feature-engineering-and-data-analysis)
15. [Machine Learning Methodology](#15-machine-learning-methodology)
16. [Job Performance Prediction](#16-job-performance-prediction)
17. [Intelligent Resource Recommendation](#17-intelligent-resource-recommendation)
18. [Model Evaluation](#18-model-evaluation)
19. [Detailed Technology Stack](#19-detailed-technology-stack)
20. [Slurm and Linux Integration](#20-slurm-and-linux-integration)
21. [Parallel and Distributed Computing](#21-parallel-and-distributed-computing)
22. [Application Development and Deployment](#22-application-development-and-deployment)
23. [Security, Reliability and Data Management](#23-security-reliability-and-data-management)
24. [Expected Outcomes](#24-expected-outcomes)
25. [Challenges and Considerations](#25-challenges-and-considerations)
26. [Future Enhancements](#26-future-enhancements)
27. [Installation and Environment Setup](#27-installation-and-environment-setup)
28. [Suggested Project Structure](#28-suggested-project-structure)
29. [References and Documentation](#29-references-and-documentation)
30. [Author](#30-author)

---

## 1. Project Overview

The **AI-Driven HPC Job Performance Prediction and Intelligent Resource Recommendation System** is an Artificial Intelligence and High-Performance Computing project focused on analysing computational workloads, predicting job execution performance, and recommending suitable computational resources.

High-Performance Computing (HPC) systems are designed to execute computationally intensive workloads using multiple processors, compute nodes, memory resources, storage systems, and high-speed communication networks.

In an HPC environment, users submit computational jobs to a workload management system such as Slurm. The scheduler manages job execution and allocates available resources according to the requested configuration and cluster scheduling policies.

Selecting appropriate resources before execution is an important challenge. Requesting insufficient CPU or memory resources can affect application performance or cause job failures. Requesting excessive resources can result in unnecessary reservations, reduced cluster availability, and inefficient resource utilization.

This project explores how historical HPC job information, data analysis, and machine-learning algorithms can support more informed resource-allocation decisions.

The proposed approach uses workload characteristics and historical execution information to investigate:

- Job execution-time prediction.
- CPU resource requirement analysis.
- Memory consumption prediction.
- HPC workload behaviour analysis.
- Resource allocation recommendations.
- Machine-learning model evaluation.
- Performance and resource utilization analysis.

### 1.1 Core Concept

The central concept is to combine HPC workload management with data-driven performance analysis.

```text
HPC Workloads
      |
      v
Slurm Job Scheduling and Execution
      |
      v
Historical Job Information
      |
      v
Data Collection and Preprocessing
      |
      v
Feature Engineering and Analysis
      |
      v
Machine Learning Models
      |
      v
Job Performance Prediction
      |
      v
Intelligent Resource Recommendation
      |
      v
Performance Evaluation and Visualization
```

### 1.2 Project Information

| Attribute               | Details                                                                                 |
| ----------------------- | --------------------------------------------------------------------------------------- |
| Project Name            | AI-Driven HPC Job Performance Prediction and Intelligent Resource Recommendation System |
| Domain                  | Artificial Intelligence and High-Performance Computing                                  |
| Subdomains              | Machine Learning, Parallel Computing, Resource Optimization                             |
| Operating System        | Ubuntu Linux                                                                            |
| Shell                   | Bash                                                                                    |
| Workload Manager        | Slurm                                                                                   |
| Programming Languages   | Python, C, C++                                                                          |
| Parallel Programming    | OpenMP, MPI, Pthreads                                                                   |
| GPU Computing           | CUDA                                                                                    |
| Machine Learning        | Scikit-learn, XGBoost, TensorFlow, PyTorch                                              |
| Data Processing         | NumPy, Pandas, SciPy                                                                    |
| Visualization           | Matplotlib, Seaborn                                                                     |
| Application Development | Streamlit, FastAPI, Flask                                                               |
| Database                | PostgreSQL                                                                              |
| Experiment Tracking     | MLflow                                                                                  |
| Containers              | Docker, Apptainer/Singularity                                                           |
| Version Control         | Git, GitHub                                                                             |
| Development Environment | Visual Studio Code, Jupyter Notebook                                                    |

---

## 2. Introduction

High-Performance Computing is used to solve large-scale computational problems that require substantial processing power, memory capacity, and parallel execution.

Traditional computing systems generally execute workloads using limited processing resources. HPC environments extend computational capability by combining multiple processors and compute nodes to execute complex applications more efficiently.

HPC is widely used in scientific research, engineering, artificial intelligence, weather forecasting, climate modelling, computational biology, numerical simulations, and large-scale data processing.

An HPC cluster typically contains:

- Login nodes for user access.
- Compute nodes for executing applications.
- CPUs and CPU cores for general-purpose computation.
- GPUs for accelerated parallel computation.
- RAM for active program data.
- Storage systems for datasets and application output.
- Communication networks for exchanging information.
- A workload manager for scheduling and resource allocation.

Slurm is used to submit, schedule, monitor, and manage computational jobs.

Although a scheduler manages the execution of jobs, users still need to estimate the resources their applications require. These estimates can be difficult because different workloads have different computational characteristics.

For example, a numerical simulation may require substantial CPU resources, while another workload may be limited by memory bandwidth or storage performance.

Machine learning can help analyse historical workload information and identify patterns between job characteristics, resource allocation, and execution performance.

The proposed project investigates the application of AI and ML techniques to support HPC workload analysis and intelligent resource planning.

---

## 3. Detailed Problem Statement

### 3.1 Background of the Problem

High-Performance Computing environments are designed to execute multiple computationally intensive workloads while sharing available computing resources among different users and applications.

An HPC cluster may contain hundreds or thousands of CPU cores, large memory capacities, multiple compute nodes, GPUs, and high-speed communication networks.

Although these resources provide substantial computational power, their efficient utilization depends on how jobs are submitted, scheduled, and executed.

In a typical HPC environment, users submit jobs through a workload manager such as Slurm. During submission, the user specifies resource requirements such as:

- Number of CPU cores.
- Number of compute nodes.
- Memory requirement.
- Maximum execution time.
- GPU requirements.
- Slurm partition or queue.
- Additional execution constraints.

These values are generally estimated before the job begins executing.

However, predicting the exact resource requirements of an application is difficult because execution behaviour depends on multiple factors, including algorithm complexity, input-data size, parallelization strategy, memory consumption, processor architecture, communication overhead, and system load.

As a result, users may request resources that are either insufficient or greater than their actual requirements.

This creates a resource-allocation and performance-management problem in HPC environments.

### 3.2 Problem 1: Inaccurate Resource Estimation

One of the major challenges in HPC job submission is estimating the appropriate resources before execution.

Different computational workloads have different resource requirements.

For example:

- A CPU-intensive application may require more CPU cores.
- A memory-intensive application may require substantial RAM.
- An I/O-intensive application may spend considerable time reading and writing data.
- A distributed application may require multiple compute nodes and efficient communication.
- A GPU-enabled application may require compatible GPU resources.

A single resource configuration cannot efficiently support every workload.

When users estimate requirements manually, they may not have enough historical information to understand the actual behaviour of a new or changing workload.

This can lead to inaccurate resource requests and inefficient cluster utilization.

**Problem:** How can historical workload characteristics be analysed to estimate suitable computational resource requirements more accurately?

### 3.3 Problem 2: CPU Resource Under-Allocation

CPU under-allocation occurs when the number of requested or allocated CPU cores is insufficient for the workload.

When a computational application receives fewer CPU resources than it requires, its execution may become slower.

Potential consequences include:

- Increased job execution time.
- Reduced parallel processing efficiency.
- Longer completion times.
- Increased waiting time for dependent tasks.
- Poor utilization of available parallelism.
- Failure to meet application deadlines.

For parallel applications, the number of allocated CPU cores should be considered together with the application's parallelization capability.

Simply allocating more CPU cores does not always improve performance. The result depends on thread efficiency, synchronization overhead, communication costs, and workload characteristics.

**Problem:** How can workload information and historical CPU utilization be used to identify more appropriate CPU allocation requirements?

### 3.4 Problem 3: Memory Under-Allocation

Memory is another important resource in HPC execution.

Applications that process large datasets, matrices, simulations, or scientific models may require significant memory.

When a job requests insufficient memory, it may encounter memory allocation failures, out-of-memory termination, excessive memory pressure, or unsuccessful execution.

Memory requirements are not always directly proportional to CPU requirements. A job with relatively few CPU cores may still require substantial memory.

Historical memory observations, such as maximum resident set size, can provide useful information about application behaviour.

However, memory measurements must be interpreted carefully because they depend on the operating system, cluster configuration, measurement interval, and job execution environment.

**Problem:** How can historical memory consumption be analysed to estimate memory requirements and reduce the risk of insufficient allocation?

### 3.5 Problem 4: Resource Over-Allocation

Over-allocation occurs when a user requests more resources than the application actually needs.

For example, a workload may request a large number of CPU cores and a high memory limit but use only a small proportion of the allocated resources.

This can result in:

- Unused CPU capacity.
- Unnecessary memory reservations.
- Reduced availability of resources for other users.
- Inefficient cluster scheduling.
- Longer queue times for resource-constrained jobs.
- Lower overall cluster resource efficiency.

In shared HPC environments, resources reserved by one job may not be available to other jobs, depending on the scheduler's allocation and sharing policies.

Therefore, excessive resource requests can affect both individual application efficiency and overall cluster scheduling.

**Problem:** How can actual resource consumption be compared with requested resources to identify over-allocation and generate more appropriate recommendations?

### 3.6 Problem 5: Uncertain Job Execution Time

Execution-time estimation is important because Slurm jobs are commonly submitted with a maximum time limit.

If the requested time is too short, a job may be terminated before completing.

If the requested time is excessively long, the job may reserve resources or be treated differently by scheduling policies, potentially affecting scheduling opportunities.

Actual execution time can vary according to:

- Input-data size.
- Algorithm complexity.
- CPU allocation.
- Memory availability.
- Parallel execution efficiency.
- Communication overhead.
- Storage performance.
- System load.
- Application configuration.

A job's execution time is therefore influenced by several interacting variables.

**Problem:** How can historical job execution records and workload features be used to predict job completion time more effectively?

### 3.7 Problem 6: Limited Use of Historical Execution Information

HPC systems can generate useful job accounting information, including job identifiers, execution states, elapsed time, allocated CPUs, requested memory, and recorded memory consumption.

However, these records may be used primarily for monitoring and accounting rather than predictive workload analysis.

Historical job records can provide information about:

- Frequently executed workloads.
- Typical execution times.
- Resource consumption patterns.
- Successful and failed jobs.
- CPU allocation behaviour.
- Memory requirements.
- Differences between workload categories.

Without systematic analysis, useful historical information may not contribute to future resource planning.

**Problem:** How can Slurm accounting information and other authorized workload records be transformed into structured datasets suitable for machine-learning analysis?

### 3.8 Problem 7: Limitations of Manual Performance Analysis

Traditional resource estimation often depends on previous experience, trial-and-error execution, and manually selected resource configurations.

This approach can be difficult to maintain when:

- Workloads become more complex.
- Input datasets increase in size.
- Application versions change.
- Different users execute different workloads.
- Computing environments change.
- Parallelization strategies are modified.

Manual analysis may also make it difficult to compare multiple workloads consistently.

Machine-learning techniques provide a systematic way to identify patterns from historical observations.

**Problem:** How can predictive modelling support more consistent workload analysis and resource planning?

### 3.9 Problem 8: Different Workload Characteristics

HPC workloads are not identical.

A CPU-intensive workload, memory-intensive workload, GPU-enabled application, and distributed MPI application may exhibit very different performance characteristics.

A predictive model trained without considering workload differences may produce unreliable recommendations for certain application categories.

For example:

- CPU-bound applications may benefit from additional processing resources.
- Memory-bound applications may be limited by memory capacity or bandwidth.
- I/O-bound applications may not improve significantly through additional CPU cores.
- MPI applications may be affected by communication and synchronization overhead.
- GPU applications depend on accelerator availability and the suitability of their algorithms for GPU execution.

**Problem:** How can workload characteristics be incorporated into the prediction process so that recommendations reflect the computational behaviour of different applications?

### 3.10 Problem 9: Lack of an Integrated Prediction and Recommendation Workflow

Job scheduling, historical data collection, machine-learning analysis, and resource recommendation are separate activities.

Without an integrated workflow, users may need to collect job information manually, prepare datasets separately, execute prediction scripts, and interpret results independently.

This creates additional complexity and makes it difficult to use historical workload information consistently.

A structured system can connect these activities through a common workflow.

**Problem:** How can HPC job information, machine-learning models, and resource recommendation mechanisms be organized into a single logical system for workload analysis and decision support?

### 3.11 Overall Problem Definition

The central problem addressed by this project is the difficulty of accurately estimating HPC job performance and selecting suitable computational resources before execution.

Traditional resource allocation depends heavily on user estimates and previous experience. Inaccurate estimates can cause insufficient resource allocation, unnecessary resource reservations, inefficient cluster utilization, and unpredictable job execution times.

At the same time, historical HPC job records contain valuable information about workload characteristics, requested resources, actual execution time, and observed resource consumption. These records can be analysed to identify patterns and develop predictive models.

Therefore, there is a need to investigate a data-driven approach that uses historical HPC job information and machine-learning techniques to predict job performance and recommend suitable resource configurations.

The proposed **AI-Driven HPC Job Performance Prediction and Intelligent Resource Recommendation System** aims to address this challenge by combining Slurm-based workload information, data preprocessing, feature engineering, machine-learning algorithms, performance evaluation, and resource recommendation techniques.

The system is intended to estimate job execution performance, analyse CPU and memory requirements, and provide resource suggestions that users can review before submitting future workloads.

The ultimate objective is to support informed resource-allocation decisions, improve understanding of HPC workload behaviour, and investigate opportunities for more efficient utilization of shared computing resources.

### 3.12 Problem-to-Solution Mapping

| Identified Problem             | Proposed Approach                       | Expected Benefit                           |
| ------------------------------ | --------------------------------------- | ------------------------------------------ |
| Inaccurate resource estimation | Historical workload analysis            | Better-informed resource requests          |
| CPU under-allocation           | CPU utilization analysis and prediction | More appropriate CPU allocation            |
| Memory under-allocation        | Memory consumption analysis             | Reduced risk of insufficient memory        |
| Resource over-allocation       | Requested-versus-observed comparison    | Identification of unnecessary reservations |
| Uncertain execution time       | Regression-based prediction             | Better execution-time estimation           |
| Underused historical records   | Slurm accounting data analysis          | Improved workload understanding            |
| Manual analysis                | Automated data-processing workflow      | Consistent and repeatable analysis         |
| Different workload types       | Workload feature engineering            | More workload-aware predictions            |
| Separate analysis activities   | Integrated prediction workflow          | Easier result interpretation               |

---

## 4. Motivation

The motivation behind this project is to explore how Artificial Intelligence can contribute to more efficient HPC resource planning.

HPC systems provide powerful computing resources, but efficient utilization depends on selecting suitable configurations for individual workloads.

Machine-learning techniques can identify patterns in historical job records and estimate how workloads may behave under different resource configurations.

The project is motivated by the following considerations:

1. Improving understanding of HPC workload characteristics.
2. Reducing dependence on manual resource estimation.
3. Investigating data-driven job performance prediction.
4. Understanding the relationship between CPU, memory, and execution time.
5. Exploring AI-based resource recommendation.
6. Combining HPC technologies with modern machine-learning frameworks.
7. Studying practical integration between Linux, Slurm, parallel computing, and AI.

---

## 5. Project Objectives

The major objectives are:

- Study HPC architecture and cluster-based computing.
- Understand Slurm job scheduling and resource management.
- Work with Ubuntu Linux and Bash scripting.
- Analyse HPC job execution and accounting records.
- Develop data collection and preprocessing workflows.
- Identify useful workload and system-resource features.
- Analyse CPU utilization and memory consumption.
- Explore job execution-time prediction.
- Investigate memory requirement prediction.
- Apply regression and machine-learning algorithms.
- Compare different predictive models.
- Generate CPU, memory, and execution-time recommendations.
- Evaluate model performance using appropriate metrics.
- Explore parallel programming using OpenMP, MPI, and Pthreads.
- Study GPU computing using CUDA.
- Explore reproducible execution environments using containers.
- Investigate dashboard and API-based presentation of results.

---

## 6. Project Scope

### 6.1 Included Areas

The project covers the following technical areas:

- HPC workload management.
- Slurm job scheduling and accounting.
- Linux and Bash automation.
- C, C++, and Python programming.
- Parallel and distributed computing.
- Historical job-data analysis.
- Data preprocessing and feature engineering.
- Machine-learning-based prediction.
- CPU and memory resource analysis.
- Resource recommendation.
- Model evaluation.
- Data visualization.
- Application development and deployment concepts.

### 6.2 Potential Prediction Targets

| Prediction Target    | Description                                          |
| -------------------- | ---------------------------------------------------- |
| Job Execution Time   | Estimate how long a job may take to complete         |
| Memory Requirement   | Estimate memory consumption                          |
| CPU Requirement      | Investigate suitable CPU allocation                  |
| Resource Utilization | Analyse the efficiency of requested resources        |
| Workload Category    | Classify jobs based on computational characteristics |

### 6.3 Scope Limitations

The accuracy of the system depends on the quality and quantity of available job records.

Recommendations must account for:

- Slurm partition limits.
- Available cluster resources.
- Application parallelization behaviour.
- Hardware differences.
- Scheduling policies.
- Workload variability.

The system is a decision-support approach. It should not automatically modify production scheduling policies or submit jobs without appropriate authorization and validation.

---

## 7. HPC Fundamentals

### 7.1 HPC Architecture

| Component    | Description                                    |
| ------------ | ---------------------------------------------- |
| Login Node   | Provides access to the cluster                 |
| Compute Node | Executes computational applications            |
| CPU          | Performs general-purpose computation           |
| CPU Cores    | Execute processing tasks                       |
| RAM          | Stores active application data                 |
| GPU          | Accelerates suitable computations              |
| Storage      | Stores datasets and application output         |
| Network      | Enables communication between nodes            |
| Scheduler    | Manages job scheduling and resource allocation |

### 7.2 Important HPC Performance Concepts

| Concept                | Explanation                                        |
| ---------------------- | -------------------------------------------------- |
| Execution Time         | Time required to complete a workload               |
| CPU Utilization        | Degree of CPU activity during execution            |
| Memory Utilization     | Amount of memory consumed                          |
| Speedup                | Improvement compared with a reference execution    |
| Parallel Efficiency    | Effectiveness of parallel resource usage           |
| Scalability            | Ability to handle increased workloads or resources |
| Load Balancing         | Distribution of work across processing units       |
| Communication Overhead | Time spent exchanging information                  |
| I/O Performance        | Efficiency of data input and output                |

---

## 8. Slurm Workload Management

Slurm (Simple Linux Utility for Resource Management) is an open-source workload manager and job scheduler used in HPC environments.

It supports job submission, resource allocation, scheduling, execution monitoring, and accounting.

### 8.1 Important Slurm Commands

| Command    | Purpose                                        |
| ---------- | ---------------------------------------------- |
| `sbatch`   | Submit batch jobs                              |
| `squeue`   | Display queued and running jobs                |
| `sinfo`    | Display node and partition information         |
| `sacct`    | Retrieve historical job accounting information |
| `sstat`    | Inspect available statistics for running jobs  |
| `srun`     | Launch job steps and parallel tasks            |
| `scancel`  | Cancel jobs                                    |
| `scontrol` | Inspect and manage Slurm information           |
| `salloc`   | Request an interactive resource allocation     |

### 8.2 Important Job Attributes

| Attribute | Meaning                          |
| --------- | -------------------------------- |
| JobID     | Unique job identifier            |
| JobName   | Job name                         |
| JobState  | Execution state                  |
| ReqCPUS   | Requested CPUs                   |
| AllocCPUS | Allocated CPUs                   |
| ReqMem    | Requested memory                 |
| MaxRSS    | Maximum recorded resident memory |
| Elapsed   | Actual elapsed time              |
| CPUTime   | Recorded CPU time                |
| NNodes    | Number of allocated nodes        |
| Partition | Selected partition               |
| ExitCode  | Job exit information             |

The exact accounting fields available depend on the Slurm configuration and cluster administrator settings.

### 8.3 Slurm Job Lifecycle

```text
User
  |
  v
Prepare Batch Script
  |
  v
Submit Using sbatch
  |
  v
Slurm Scheduler
  |
  v
Pending / Queue
  |
  v
Resource Allocation
  |
  v
Execution on Compute Nodes
  |
  v
Job Completion
  |
  v
Slurm Accounting
  |
  v
Historical Data Analysis
```

---

## 9. Proposed System

The proposed system uses historical HPC workload information to support performance prediction and resource recommendation.

It is organized into the following major components.

### 9.1 Job Data Collection

Collect historical job information from authorized Slurm accounting records and other permitted sources.

### 9.2 Data Preprocessing

Clean raw records, standardize units, handle missing values, and prepare structured datasets.

### 9.3 Feature Engineering

Identify workload and resource characteristics that may influence job performance.

### 9.4 Machine Learning

Train suitable predictive models using historical job information.

### 9.5 Performance Prediction

Estimate job execution time and investigate memory and CPU requirement prediction.

### 9.6 Resource Recommendation

Use predictions and workload characteristics to generate resource suggestions.

### 9.7 Evaluation

Evaluate prediction quality and recommendation effectiveness using historical or experimental observations.

---

## 10. System Architecture

```text
                 USER / HPC APPLICATION
                          |
                          v
                 UBUNTU LINUX ENVIRONMENT
                          |
                          v
                  SLURM WORKLOAD MANAGER
                          |
                          v
                   HPC JOB EXECUTION
                          |
             +------------+------------+
             |            |            |
             v            v            v
            CPU          RAM          GPU
             |            |            |
             +------------+------------+
                          |
                          v
                JOB ACCOUNTING RECORDS
                          |
                          v
                 DATA COLLECTION LAYER
                          |
                          v
                DATA PREPROCESSING LAYER
                          |
                          v
                  FEATURE ENGINEERING
                          |
                          v
                MACHINE LEARNING LAYER
                          |
             +------------+------------+
             |            |            |
             v            v            v
        TIME MODEL   MEMORY MODEL   CPU ANALYSIS
             |            |            |
             +------------+------------+
                          |
                          v
               RESOURCE RECOMMENDATION
                          |
                          v
                  MODEL EVALUATION
                          |
                          v
              DASHBOARD / API / REPORTS
```

### 10.1 Architecture Components

| Layer            | Responsibility                                                   |
| ---------------- | ---------------------------------------------------------------- |
| Infrastructure   | Provides compute nodes, processors, memory, storage, and network |
| Operating System | Provides the Linux execution environment                         |
| Scheduling       | Manages HPC job execution and allocation                         |
| Data Collection  | Retrieves job execution and accounting records                   |
| Data Engineering | Cleans and prepares historical records                           |
| Machine Learning | Develops and evaluates predictive models                         |
| Recommendation   | Generates resource suggestions                                   |
| Application      | Presents predictions and analysis results                        |

---

## 11. End-to-End System Workflow

| Stage | Activity                        | Expected Output         |
| ----- | ------------------------------- | ----------------------- |
| 1     | Prepare computational workloads | Executable applications |
| 2     | Submit jobs through Slurm       | Job records             |
| 3     | Execute HPC workloads           | Execution metrics       |
| 4     | Collect accounting information  | Historical dataset      |
| 5     | Clean and preprocess data       | Structured dataset      |
| 6     | Perform exploratory analysis    | Workload insights       |
| 7     | Engineer features               | ML-ready dataset        |
| 8     | Train models                    | Predictive models       |
| 9     | Predict performance             | Prediction results      |
| 10    | Generate recommendations        | Resource suggestions    |
| 11    | Evaluate models                 | Evaluation metrics      |
| 12    | Visualize results               | Reports and dashboards  |

---

## 12. HPC Job Data Collection

Historical job information is the foundation of the prediction process.

### 12.1 Potential Data Sources

- Slurm accounting records.
- Slurm job status information.
- Authorized cluster monitoring metrics.
- Experimental execution results.
- Historical HPC workload datasets.

### 12.2 Example Slurm Data Collection

```bash
sacct --starttime=2026-01-01 \
      --format=JobID,JobName,State,Elapsed,AllocCPUS,ReqMem,MaxRSS,ExitCode \
      --parsable2 \
      > hpc_job_history.txt
```

The date is illustrative and should be adjusted to the available accounting history.

### 12.3 Data Quality

Collected records should be checked for:

- Duplicate jobs.
- Missing values.
- Incomplete execution records.
- Inconsistent memory units.
- Invalid execution times.
- Failed and cancelled jobs.
- Differences in cluster configuration.

Failed and cancelled jobs should not automatically be treated as normal completed jobs. Their treatment depends on the prediction task.

---

## 13. Data Preprocessing

Raw job records are not always directly suitable for machine learning.

Preprocessing prepares the data for reliable analysis.

### 13.1 Cleaning

- Remove duplicate records.
- Handle missing values.
- Correct data types.
- Investigate invalid values.
- Standardize time and memory units.

### 13.2 Transformation

- Convert elapsed time into seconds.
- Convert memory values into a common unit.
- Encode categorical fields.
- Normalize numerical fields where appropriate.
- Separate input features and target variables.

### 13.3 Dataset Splitting

The dataset can be separated into:

- Training data.
- Validation data.
- Testing data.

For historical workload records, chronological splitting can help evaluate how well a model predicts future jobs using older job information.

---

## 14. Feature Engineering and Data Analysis

Feature engineering identifies the characteristics that may influence job execution performance.

### 14.1 Potential Features

| Feature          | Description                         |
| ---------------- | ----------------------------------- |
| Requested CPUs   | CPU resources requested by the user |
| Allocated CPUs   | CPUs allocated by Slurm             |
| Requested Memory | Requested memory reservation        |
| Maximum RSS      | Recorded maximum resident memory    |
| Elapsed Time     | Actual job execution duration       |
| CPU Time         | Recorded CPU consumption            |
| Node Count       | Number of allocated nodes           |
| Partition        | Slurm partition                     |
| Workload Type    | Computational workload category     |
| Job State        | Recorded execution status           |

### 14.2 Exploratory Data Analysis

Potential analysis includes:

- Job execution-time distributions.
- CPU allocation distributions.
- Memory consumption patterns.
- Requested-versus-observed resources.
- Job completion statistics.
- Correlation between workload features.
- Performance comparisons across workload categories.

### 14.3 Data Leakage Prevention

A model that predicts execution time before a job starts must not use actual elapsed time as an input feature.

Similarly, actual maximum memory consumption cannot be used to predict that same value before execution.

Only information available at the intended prediction time should be used as model input.

---

## 15. Machine Learning Methodology

Machine learning can identify relationships between HPC workload characteristics and observed job performance.

### 15.1 Supervised Learning

Supervised learning uses historical observations containing input features and known target values.

Example:

**Input features:**

- Requested CPU cores.
- Requested memory.
- Node count.
- Workload category.
- Available pre-execution job information.

**Target:**

- Actual execution time.

A regression model learns relationships between the inputs and target values.

### 15.2 Candidate Algorithms

| Algorithm                 | Purpose                                 |
| ------------------------- | --------------------------------------- |
| Linear Regression         | Baseline regression                     |
| Decision Tree             | Non-linear prediction                   |
| Random Forest             | Ensemble-based regression               |
| Gradient Boosting         | Improved structured-data prediction     |
| XGBoost                   | Gradient-boosted tree modelling         |
| Support Vector Regression | Regression using support-vector methods |
| Neural Networks           | Modelling more complex relationships    |

### 15.3 Model Development Workflow

```text
Historical Dataset
        |
        v
Data Cleaning
        |
        v
Feature Engineering
        |
        v
Train / Validation / Test Split
        |
        v
Model Training
        |
        v
Hyperparameter Tuning
        |
        v
Prediction
        |
        v
Model Evaluation
        |
        v
Model Selection
```

---

## 16. Job Performance Prediction

### 16.1 Execution-Time Prediction

The system investigates estimating job execution time from workload characteristics and historical job records.

Potential input features:

- Requested CPUs.
- Requested memory.
- Number of nodes.
- Workload category.
- Application characteristics.
- Other information available before execution.

Potential output:

- Predicted execution time.

### 16.2 Memory Prediction

Memory prediction investigates the relationship between workload characteristics and observed memory consumption.

Potential output:

- Estimated memory requirement.

### 16.3 CPU Resource Analysis

CPU analysis compares requested and observed resources to identify possible under-allocation or over-allocation.

### 16.4 Workload Classification

An additional approach is to classify workloads as:

- CPU-intensive.
- Memory-intensive.
- I/O-intensive.
- MPI-based.
- GPU-enabled.

Workload classification should be based on actual workload information or measured behaviour.

---

## 17. Intelligent Resource Recommendation

The recommendation component converts model predictions into practical resource suggestions.

### 17.1 CPU Recommendation

Analyse workload characteristics, CPU utilization, and model predictions to suggest an appropriate CPU allocation.

### 17.2 Memory Recommendation

Estimate memory requirements and apply a configurable safety margin.

### 17.3 Execution-Time Recommendation

Use predicted execution time to suggest a suitable Slurm time limit, subject to partition constraints and a safety margin.

### 17.4 Recommendation Process

1. Receive job characteristics.
2. Validate available input information.
3. Generate performance predictions.
4. Estimate CPU and memory requirements.
5. Apply configurable safety margins.
6. Check cluster and partition constraints.
7. Generate resource suggestions.
8. Explain the recommendation.
9. Allow users to review the configuration before submission.

### 17.5 Example Recommendation Format

| Resource   | Requested Value     | Suggested Value                  |
| ---------- | ------------------- | -------------------------------- |
| CPU cores  | User-provided value | Model-generated suggestion       |
| Memory     | User-provided value | Model-generated suggestion       |
| Time limit | User-provided value | Model-generated suggestion       |
| Reason     | Manual estimate     | Prediction and workload analysis |

The values are illustrative. Actual recommendations require a trained and validated model.

---

## 18. Model Evaluation

Model evaluation determines whether predictions are sufficiently accurate and useful.

### 18.1 Mean Absolute Error (MAE)

[
MAE=\frac{1}{n}\sum\_{i=1}^{n}|y_i-\hat{y}\_i|
]

Measures the average absolute difference between actual and predicted values.

### 18.2 Root Mean Squared Error (RMSE)

[
RMSE=\sqrt{\frac{1}{n}\sum\_{i=1}^{n}(y_i-\hat{y}\_i)^2}
]

Penalizes larger prediction errors more strongly.

### 18.3 R-squared Score

[
R^2=1-\frac{\sum\_{i=1}^{n}(y_i-\hat{y}*i)^2}{\sum*{i=1}^{n}(y_i-\bar{y})^2}
]

Measures the proportion of target variation explained by the regression model.

### 18.4 Additional Evaluation Criteria

- CPU allocation efficiency.
- Memory allocation efficiency.
- Job execution-time estimation error.
- Recommendation safety.
- Resource utilization.
- Model generalization.
- Performance across different workload categories.

No accuracy or performance improvement should be claimed without experimental results.

---

## 19. Detailed Technology Stack

The project uses technologies across Linux administration, HPC workload management, programming, parallel computing, machine learning, data engineering, visualization, application development, and deployment.

The following list includes all technologies confirmed for this project environment. Their presence in the technology stack does not imply that every tool is integrated into one executable pipeline.

### 19.1 Operating System and System Environment

| Technology | Role                                                                                                          |
| ---------- | ------------------------------------------------------------------------------------------------------------- |
| Ubuntu     | Linux-based environment for application development, HPC tools, shell scripting, and computational execution. |
| Bash       | Automates commands, scripts, data collection, job submission, and repeatable workflows.                       |
| SSH        | Provides secure remote access to authorized Linux servers and HPC clusters.                                   |

### 19.2 Programming Languages

| Technology | Role                                                                                                 |
| ---------- | ---------------------------------------------------------------------------------------------------- |
| Python     | Data processing, machine learning, predictive modelling, automation, and application development.    |
| C          | Systems programming, memory management, and performance-oriented computational applications.         |
| C++        | Object-oriented programming, computational algorithms, and high-performance application development. |

### 19.3 Compilers and Build Systems

| Technology | Role                                                                          |
| ---------- | ----------------------------------------------------------------------------- |
| GCC        | GNU compiler collection used for C compilation.                               |
| G++        | GNU C++ compiler used to compile C++ applications.                            |
| CMake      | Manages project configuration and generates build files for C/C++ projects.   |
| Makefile   | Automates compilation, build dependencies, and repeatable application builds. |

### 19.4 HPC Workload Management

| Technology | Role                                                                                     |
| ---------- | ---------------------------------------------------------------------------------------- |
| Slurm      | Schedules HPC jobs, allocates resources, manages execution, and provides job accounting. |
| sbatch     | Submits batch jobs.                                                                      |
| squeue     | Monitors queued and running jobs.                                                        |
| sinfo      | Displays node and partition information.                                                 |
| sacct      | Retrieves historical job accounting information.                                         |
| sstat      | Displays available statistics for running jobs.                                          |
| srun       | Launches job steps and parallel tasks.                                                   |
| scancel    | Cancels jobs.                                                                            |

### 19.5 Parallel and Distributed Computing

| Technology | Role                                                                             |
| ---------- | -------------------------------------------------------------------------------- |
| OpenMP     | Shared-memory parallel programming using threads and compiler directives.        |
| Pthreads   | Low-level POSIX thread creation, synchronization, and management.                |
| MPI        | Distributed-memory parallel computing through message passing between processes. |
| CUDA       | GPU programming and acceleration for compatible NVIDIA hardware.                 |

### 19.6 Containers and Reproducible Environments

| Technology  | Role                                                             |
| ----------- | ---------------------------------------------------------------- |
| Docker      | Packages applications and dependencies into containers.          |
| Apptainer   | Supports container execution in scientific and HPC environments. |
| Singularity | Container technology and ecosystem associated with Apptainer.    |

### 19.7 Data Processing and Scientific Computing

| Technology | Role                                                                    |
| ---------- | ----------------------------------------------------------------------- |
| NumPy      | Numerical arrays, mathematical functions, and vectorized computation.   |
| Pandas     | DataFrames, data cleaning, filtering, aggregation, and transformation.  |
| SciPy      | Scientific algorithms, optimization, statistics, and numerical methods. |
| Joblib     | Model serialization and selected parallel processing tasks.             |

### 19.8 Machine Learning and Deep Learning

| Technology   | Role                                                                        |
| ------------ | --------------------------------------------------------------------------- |
| Scikit-learn | Regression, classification, preprocessing, model selection, and evaluation. |
| XGBoost      | Gradient-boosted decision trees for structured-data prediction.             |
| TensorFlow   | Neural-network development, training, and deep-learning workflows.          |
| PyTorch      | Tensor computation and flexible neural-network development.                 |

### 19.9 Data Visualization and Interactive Development

| Technology       | Role                                                                      |
| ---------------- | ------------------------------------------------------------------------- |
| Matplotlib       | Visualizes execution times, resource consumption, and prediction results. |
| Seaborn          | Statistical plots, correlations, distributions, and workload analysis.    |
| Jupyter Notebook | Interactive development, experimentation, and exploratory data analysis.  |

### 19.10 Application Development and APIs

| Technology | Role                                                                       |
| ---------- | -------------------------------------------------------------------------- |
| Streamlit  | Interactive dashboard development for job analysis and prediction results. |
| FastAPI    | REST API development for model inference and application integration.      |
| Flask      | Lightweight web application and API development.                           |

### 19.11 Database and Experiment Management

| Technology | Role                                                                                                |
| ---------- | --------------------------------------------------------------------------------------------------- |
| PostgreSQL | Structured storage for job records, resource information, prediction results, and application data. |
| MLflow     | Experiment tracking, parameter logging, metric recording, and model lifecycle management.           |

### 19.12 Development and Version Control

| Technology         | Role                                                                                 |
| ------------------ | ------------------------------------------------------------------------------------ |
| Visual Studio Code | Development environment for Python, C/C++, Bash, and project documentation.          |
| Git                | Source-code version control and change tracking.                                     |
| GitHub             | Remote repository hosting, collaboration, source-code management, and documentation. |

### 19.13 Complete Technology Summary

| Category                | Technologies                   |
| ----------------------- | ------------------------------ |
| Operating System        | Ubuntu                         |
| Shell                   | Bash                           |
| Remote Access           | SSH                            |
| Programming Languages   | Python, C, C++                 |
| Compilers               | GCC, G++                       |
| Build Tools             | CMake, Makefile                |
| HPC Scheduler           | Slurm                          |
| Parallel Computing      | OpenMP, Pthreads, MPI          |
| GPU Computing           | CUDA                           |
| Containers              | Docker, Apptainer, Singularity |
| Data Engineering        | NumPy, Pandas, SciPy           |
| Machine Learning        | Scikit-learn, XGBoost          |
| Deep Learning           | TensorFlow, PyTorch            |
| Model Utilities         | Joblib                         |
| Visualization           | Matplotlib, Seaborn            |
| Interactive Development | Jupyter Notebook               |
| Web Application         | Streamlit, Flask               |
| API Framework           | FastAPI                        |
| Database                | PostgreSQL                     |
| Experiment Tracking     | MLflow                         |
| IDE                     | Visual Studio Code             |
| Version Control         | Git, GitHub                    |

---

## 20. Slurm and Linux Integration

### 20.1 Example Job Submission Script

```bash
#!/bin/bash

#SBATCH --job-name=hpc_ai_project
#SBATCH --output=logs/job_%j.out
#SBATCH --error=logs/job_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00

echo "Job ID: $SLURM_JOB_ID"
echo "Hostname: $(hostname)"
echo "Allocated CPUs: $SLURM_CPUS_PER_TASK"

python3 src/train_model.py

echo "Job execution completed."
```

Submit the job:

```bash
sbatch job_submission.sh
```

Monitor jobs:

```bash
squeue -u "$USER"
```

Inspect cluster information:

```bash
sinfo
```

Retrieve accounting information:

```bash
sacct -j JOB_ID \
      --format=JobID,JobName,State,Elapsed,AllocCPUS,ReqMem,MaxRSS,ExitCode
```

Cancel a job:

```bash
scancel JOB_ID
```

The script is an example and assumes that the referenced Python file, log directory, Slurm configuration, and cluster permissions are available.

---

## 21. Parallel and Distributed Computing

### 21.1 OpenMP

OpenMP supports shared-memory parallel execution.

```c
#include <stdio.h>
#include <omp.h>

int main(void)
{
    #pragma omp parallel
    {
        printf("Hello from thread %d\n",
               omp_get_thread_num());
    }

    return 0;
}
```

Compile:

```bash
gcc -fopenmp openmp_example.c -o openmp_example
```

### 21.2 Pthreads

Pthreads supports thread-level programming.

```c
#include <stdio.h>
#include <pthread.h>

void *worker(void *arg)
{
    printf("Thread is executing.\n");
    return NULL;
}

int main(void)
{
    pthread_t thread;

    pthread_create(&thread, NULL, worker, NULL);
    pthread_join(thread, NULL);

    return 0;
}
```

Compile:

```bash
gcc pthread_example.c -o pthread_example -pthread
```

### 21.3 MPI

MPI supports distributed-memory communication.

```c
#include <stdio.h>
#include <mpi.h>

int main(int argc, char **argv)
{
    int rank, size;

    MPI_Init(&argc, &argv);

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    printf("Hello from process %d of %d\n", rank, size);

    MPI_Finalize();

    return 0;
}
```

Compile using an MPI compiler wrapper:

```bash
mpicc mpi_example.c -o mpi_example
```

### 21.4 CUDA

CUDA supports GPU-accelerated execution on compatible NVIDIA hardware.

Potential applications include:

- Matrix operations.
- Numerical simulation.
- Scientific computing.
- Deep learning.
- Large-scale parallel computation.

---

## 22. Application Development and Deployment

### Streamlit

Can provide an interactive dashboard for:

- Uploading workload datasets.
- Viewing job execution statistics.
- Displaying predictions.
- Comparing resource requirements.
- Visualizing evaluation metrics.

### FastAPI

Can expose prediction functionality through REST endpoints.

Potential endpoints:

```text
/predict/runtime
/predict/memory
/recommend/resources
/model/metrics
```

These are proposed endpoint examples, not a claim that these endpoints are already implemented.

### Flask

Can provide lightweight web application functionality and model-serving endpoints.

### PostgreSQL

Can store structured information such as:

- Historical job records.
- Workload metadata.
- Resource configurations.
- Prediction results.
- Recommendation history.

### MLflow

Can record:

- Model parameters.
- Training configurations.
- Evaluation metrics.
- Model artifacts.
- Experiment history.

### Docker and Apptainer

Can support reproducible environments and dependency management. Apptainer is particularly relevant to shared HPC environments, subject to cluster policy.

---

## 23. Security, Reliability and Data Management

Important considerations include:

- Collect only authorized HPC accounting information.
- Protect user and cluster information.
- Do not commit passwords, tokens, or private keys.
- Validate datasets before model training.
- Keep raw and processed datasets separate.
- Record model parameters and experiment results.
- Validate resource recommendations against cluster constraints.
- Communicate prediction uncertainty.
- Review recommendations before production job submission.
- Follow container security and cluster execution policies.
- Maintain reproducible software environments.

---

## 24. Expected Outcomes

The project aims to investigate how AI-based analysis can support HPC workload performance prediction and resource planning.

Potential outcomes include:

- Historical HPC job dataset.
- Structured job execution analysis.
- CPU and memory consumption analysis.
- Job execution-time prediction.
- Memory requirement estimation.
- Workload characterization.
- Intelligent resource recommendations.
- Comparison of machine-learning models.
- Performance evaluation reports.
- Visual analysis of actual and predicted results.
- A foundation for further HPC optimization research.

Actual outcomes and performance improvements must be established through implementation and experiments.

---

## 25. Challenges and Considerations

| Challenge                     | Consideration                                          |
| ----------------------------- | ------------------------------------------------------ |
| Incomplete job records        | Validate missing and incomplete accounting information |
| Different workload categories | Analyse workloads separately where appropriate         |
| Data quality                  | Standardize formats and measurement units              |
| Hardware differences          | Account for node and processor differences             |
| Model generalization          | Test on unseen jobs and future workloads               |
| Data leakage                  | Use only information available at prediction time      |
| Resource constraints          | Respect Slurm partition limits                         |
| Prediction uncertainty        | Apply safety margins and communicate confidence        |
| Parallel execution            | Consider synchronization and communication overhead    |
| GPU availability              | Verify compatible hardware and CUDA configuration      |

---

## 26. Future Enhancements

Potential improvements include:

1. Automated Slurm accounting data collection.
2. Advanced workload classification.
3. Comparison of multiple machine-learning models.
4. Improved execution-time prediction.
5. CPU and memory requirement estimation.
6. Adaptive resource recommendation.
7. Prediction uncertainty estimation.
8. Integration with supported Slurm interfaces.
9. Interactive Streamlit dashboard.
10. FastAPI-based model-serving architecture.
11. PostgreSQL-based workload history management.
12. MLflow-based experiment tracking.
13. Apptainer-based reproducible execution.
14. GPU workload analysis.
15. Multi-node MPI performance analysis.
16. Model evaluation across different HPC environments.
17. Monitoring and visualization of resource utilization.
18. Integration with authorized cluster monitoring systems.

---

## 27. Installation and Environment Setup

### 27.1 Clone the Repository

```bash
git clone https://github.com/pratikabhang/AI-DRIVEN-HPC-JOB-PERFORMANCE-PREDICTION-AND-RESOURCE-RECOMMENDATION-SYSTEM.git

cd AI-DRIVEN-HPC-JOB-PERFORMANCE-PREDICTION-AND-RESOURCE-RECOMMENDATION-SYSTEM
```

### 27.2 Check Python

```bash
python3 --version
```

### 27.3 Create a Virtual Environment

```bash
python3 -m venv .venv

source .venv/bin/activate
```

### 27.4 Install Data Science and Machine Learning Libraries

```bash
python3 -m pip install --upgrade pip

pip install numpy pandas scipy scikit-learn \
            matplotlib seaborn joblib jupyter \
            xgboost tensorflow torch
```

### 27.5 Install Application Libraries

```bash
pip install streamlit fastapi flask \
            "uvicorn[standard]" mlflow \
            psycopg2-binary
```

### 27.6 Check Compilers

```bash
gcc --version
g++ --version
```

### 27.7 Check Slurm Client Tools

```bash
sbatch --version
squeue --version
sacct --version
```

These commands check whether client tools are available. Actual job scheduling and accounting require access to a configured Slurm environment.

Package installation and hardware requirements vary by environment. CUDA, MPI, GPU frameworks, and container runtimes require compatible system-level components.

---

## 28. Suggested Project Structure

The following structure is a suggested organization for a modular implementation. It should be adjusted to match the actual repository files.

```text
AI-DRIVEN-HPC-JOB-PERFORMANCE-PREDICTION/
│
├── data/
│   ├── raw/
│   └── processed/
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
├── parallel/
│   ├── openmp/
│   ├── pthreads/
│   ├── mpi/
│   └── cuda/
│
├── scripts/
│   ├── collect_slurm_data.sh
│   └── run_pipeline.sh
│
├── slurm/
│   └── job_submission.sh
│
├── app/
│   ├── streamlit_app.py
│   ├── api.py
│   └── flask_app.py
│
├── models/
│
├── results/
│
├── logs/
│
├── Dockerfile
├── CMakeLists.txt
├── Makefile
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 29. References and Documentation

### HPC and Slurm

- [Slurm Workload Manager](https://slurm.schedmd.com/documentation.html)
- [Slurm Quick Start](https://slurm.schedmd.com/quickstart.html)
- [Slurm sbatch](https://slurm.schedmd.com/sbatch.html)
- [Slurm squeue](https://slurm.schedmd.com/squeue.html)
- [Slurm sacct](https://slurm.schedmd.com/sacct.html)

### Linux and Shell Scripting

- [Ubuntu Documentation](https://ubuntu.com/server/docs/)
- [GNU Bash Manual](https://www.gnu.org/software/bash/manual/)
- [Linux Kernel Documentation](https://docs.kernel.org/)

### Programming and Build Systems

- [Python Documentation](https://docs.python.org/3/)
- [GCC Documentation](https://gcc.gnu.org/onlinedocs/)
- [CMake Documentation](https://cmake.org/documentation/)
- [Git Documentation](https://git-scm.com/doc)

### Parallel and GPU Computing

- [OpenMP Specifications](https://www.openmp.org/specifications/)
- [MPI Forum](https://www.mpi-forum.org/)
- [CUDA Documentation](https://docs.nvidia.com/cuda/)
- [POSIX Threads Documentation](https://man7.org/linux/man-pages/man7/pthreads.7.html)

### Machine Learning and Data Science

- [Scikit-learn](https://scikit-learn.org/stable/)
- [XGBoost](https://xgboost.readthedocs.io/)
- [TensorFlow](https://www.tensorflow.org/learn)
- [PyTorch](https://pytorch.org/docs/stable/)
- [NumPy](https://numpy.org/doc/)
- [Pandas](https://pandas.pydata.org/docs/)
- [SciPy](https://docs.scipy.org/doc/scipy/)
- [Joblib](https://joblib.readthedocs.io/)

### Visualization and Application Development

- [Matplotlib](https://matplotlib.org/stable/)
- [Seaborn](https://seaborn.pydata.org/)
- [Jupyter Documentation](https://docs.jupyter.org/)
- [Streamlit](https://docs.streamlit.io/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Flask](https://flask.palletsprojects.com/)

### Database, Experiment Tracking and Containers

- [PostgreSQL](https://www.postgresql.org/docs/)
- [MLflow](https://mlflow.org/docs/latest/)
- [Docker](https://docs.docker.com/)
- [Apptainer](https://apptainer.org/docs/)

### Version Control

- [GitHub Documentation](https://docs.github.com/)

---

## 30. Author

**Pratik Abhang**

**Areas of Interest:** High-Performance Computing | Artificial Intelligence | Machine Learning | Parallel Computing | Linux | Software Development

\<p align="left">   \<a href="[https://github.com/pratikabhang](https://github.com/pratikabhang)">     \<img src="[https://img.shields.io/badge/GitHub-pratikabhang-181717?style=for-the-badge&logo=github&logoColor=white](https://img.shields.io/badge/GitHub-pratikabhang-181717?style=for-the-badge\&logo=github\&logoColor=white)" alt="GitHub profile">   \</a> \</p>

**Project Repository:**

[AI-Driven HPC Job Performance Prediction and Intelligent Resource Recommendation System](https://github.com/pratikabhang/AI-DRIVEN-HPC-JOB-PERFORMANCE-PREDICTION-AND-RESOURCE-RECOMMENDATION-SYSTEM)

---

\<p align="center">

**LEARN • DEVELOP • ANALYSE • PREDICT • OPTIMIZE**

*Exploring the integration of Artificial Intelligence, Machine Learning, and High-Performance Computing to support intelligent workload analysis, performance prediction, and resource optimization.*

\</p>

\<p align="center">
&#x20; \<img src="[https://capsule-render.vercel.app/api?type=waving&color=0:0F172A,45:1D4ED8,100:06B6D4&height=110&section=footer](https://capsule-render.vercel.app/api?type=waving\&color=0:0F172A,45:1D4ED8,100:06B6D4\&height=110\&section=footer)" width="100%" alt="Project footer">
\</p>
