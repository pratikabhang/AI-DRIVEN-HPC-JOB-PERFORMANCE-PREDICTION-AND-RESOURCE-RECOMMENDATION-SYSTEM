-- live job status: nodes a job runs on and the SLURM pending reason
ALTER TABLE job_submissions ADD COLUMN node_list TEXT;
ALTER TABLE job_submissions ADD COLUMN pending_reason TEXT;
