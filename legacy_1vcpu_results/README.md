# Archived results from the original single-vCPU virtual machine

Everything here was measured on ONE virtual machine with ONE core (Ubuntu 24.04, 1 vCPU Xeon). It is kept only
as the reference for the original report / paper / slides. **Do not copy it back into `data/` or `artifacts/`**:
models describe the machine they were trained on, and mixing 1-core rows into a multi-node dataset would be wrong.
The cluster workflow (`make cluster-pipeline`) produces fresh data, models, figures and reports for your cluster.
