# 00 - Step-by-step: full setup and first run (masternode + worknode1, worknode2, worknode3)

Project guide: **Dr. Siddhivinayak Kulkarni** | Team: Akanksha Jadhao, Harshal Wasekar, Kaveri Jarhad, Pratik Abhang, Shubhangi Khavle

The four machines are called **`masternode`**, **`worknode1`**, **`worknode2`**, **`worknode3`**. Follow the parts in order. Every command says **where** to type it.
Example addresses are used (192.168.1.10 - 192.168.1.13, network 192.168.1.0/24, user `hpcuser`): **replace them with yours**.

| Machine (host name) | Example IP | Role |
|---|---|---|
| `masternode` | 192.168.1.10 | SLURM controller, the dashboard, the project, the database and the models |
| `worknode1` | 192.168.1.11 | compute node (slurmd) |
| `worknode2` | 192.168.1.12 | compute node (slurmd) |
| `worknode3` | 192.168.1.13 | compute node (slurmd) |

---
## Part 0 - What you need
* 4 machines with **Ubuntu 24.04 LTS** (recommended; it has Python 3.12). Ubuntu 22.04 has Python 3.10 and the project needs **Python 3.11 or newer**: install it first or use 24.04.
* The **same user name on all four** (example `hpcuser`), with `sudo` rights.
* The four machines can reach each other over one network. Internet access (or an Ubuntu mirror) for `apt` and `pip`.
* About 2 GB of free disk space on `masternode`.

## Part 1 - Prepare ALL four machines (type on each machine)
1. **Host name** (on each machine, with its own name):
   ```bash
   sudo hostnamectl set-hostname masternode      # on worknode1: worknode1, on worknode2: worknode2, on worknode3: worknode3
   ```
   Log out and in again. Check: `hostname -s`.
2. **Name resolution**: add the four lines to `/etc/hosts` on **every** machine (`sudo nano /etc/hosts`):
   ```
   192.168.1.10 masternode
   192.168.1.11 worknode1
   192.168.1.12 worknode2
   192.168.1.13 worknode3
   ```
   Check: `ping -c1 worknode1` from `masternode`, and `ping -c1 masternode` from every worker.
3. **Clocks must agree** (SLURM and munge fail otherwise):
   ```bash
   sudo apt update && sudo apt install -y chrony && chronyc tracking
   ```
4. **Firewall**: if `sudo ufw status` says active, allow the cluster network: `sudo ufw allow from 192.168.1.0/24`. (SLURM uses ports 6817 and 6818, NFS 2049, MPI uses random high ports between the nodes.)

## Part 2 - Passwordless ssh from `masternode` to the workers
Type on **`masternode`** as `hpcuser`:
```bash
ssh-keygen -t ed25519            # press Enter three times
ssh-copy-id hpcuser@worknode1
ssh-copy-id hpcuser@worknode2
ssh-copy-id hpcuser@worknode3
for w in worknode1 worknode2 worknode3; do ssh $w hostname; done      # must print the three names without asking for a password
```

## Part 3 - SLURM (skip this part if `sinfo` on `masternode` already lists worknode1-3)
`run_all.sh` does **not** install SLURM; it needs a working one. If your SLURM already works, check it and go to Part 4:
```bash
sinfo                                  # on masternode: the 3 workers should be "idle"
srun -N3 --ntasks=3 hostname           # prints worknode1, worknode2, worknode3
```
If SLURM is not installed yet (standard Ubuntu packages; this recipe was verified only on one machine emulating the cluster, so read each result):
1. **All four machines**: `sudo apt install -y munge slurm-wlm`
2. **masternode** - create the munge key and copy it to the workers:
   ```bash
   sudo /usr/sbin/mungekey --create --force
   for w in worknode1 worknode2 worknode3; do
     sudo cat /etc/munge/munge.key | ssh $w 'sudo tee /etc/munge/munge.key >/dev/null && sudo chown munge:munge /etc/munge/munge.key && sudo chmod 400 /etc/munge/munge.key'
   done
   ```
3. **All four machines**: `sudo systemctl enable --now munge` then test from `masternode`: `munge -n | ssh worknode1 unmunge` (must say `STATUS: Success`).
4. **Each worker**: run `slurmd -C` and note `CPUs=` and `RealMemory=` (they must be written in slurm.conf exactly or smaller).
5. **masternode** - create `/etc/slurm/slurm.conf` from the template `slurm/slurm.conf.template` of this project (replace the control host with `masternode` and the three `NodeName=` lines with the values from step 4, partition `compute` with Nodes=worknode[1-3]); copy `slurm/cgroup.conf.template` to `/etc/slurm/cgroup.conf`. Then copy both files to the workers:
   ```bash
   for w in worknode1 worknode2 worknode3; do
     scp /etc/slurm/slurm.conf /etc/slurm/cgroup.conf $w:/tmp/ && ssh -t $w 'sudo mv /tmp/slurm.conf /tmp/cgroup.conf /etc/slurm/'
   done
   ```
6. **masternode**: `sudo mkdir -p /var/spool/slurmctld /var/log/slurm && sudo chown slurm:slurm /var/spool/slurmctld /var/log/slurm && sudo systemctl enable --now slurmctld`
7. **each worker**: `sudo mkdir -p /var/spool/slurmd /var/log/slurm && sudo systemctl enable --now slurmd`
8. **masternode**: `sinfo` and `sudo scontrol update nodename=worknode[1-3] state=resume` until the workers are **idle**, then `srun -N3 --ntasks=3 hostname`.
   If a node stays `down` or `inval`: read `sudo tail -n 30 /var/log/slurm/slurmd.log` on that node (usually wrong CPUs/RealMemory, a clock difference or a different munge key).

## Part 4 - Put the project on `masternode`
Type on **`masternode`** as `hpcuser`:
```bash
cd ~
unzip hpc-ai-advisor-cluster-green_v1.2_FINAL.zip
cd hpc-ai-advisor-cluster
```
The project folder (for example `/home/hpcuser/hpc-ai-advisor-cluster`) is shared with the workers over NFS **at the same path**, so use a folder inside the home of `hpcuser`, not a temporary folder.

## Part 5 - Run everything with ONE command
Type on **`masternode`**, inside the project folder:
```bash
./run_all.sh --subnet 192.168.1.0/24 --workers "worknode1 worknode2 worknode3"
```
(`--workers` can be omitted: the names `worknode1 worknode2 worknode3` from `config/config.toml` are then used.) You will be asked for your `sudo` password on `masternode` and once on each worker.
What it does, in order (each step is skipped when already done, so after any interruption **run the same command again**):

| Step | What happens | Where |
|---|---|---|
| preflight | checks Ubuntu, Python >= 3.11, sudo, SLURM (`sinfo`), build tools; stops with a clear message if something is missing | masternode |
| setup_master | installs packages, creates `.venv` with the pinned libraries, compiles the C programs, creates the database, exports the project folder over NFS to your subnet | masternode |
| setup_workers | over ssh: installs Open MPI and `time`, mounts the project folder at the same path | worknode1-3 |
| versions | makes compiler / MPI / SLURM / munge / Python versions identical on all nodes (`scripts/sync_versions.sh`) | all |
| tests | runs the automated tests | masternode |
| cluster_check | `srun` on every node, an MPI job across all nodes, SLURM job with accounting | all |
| examples, dataset, train_report | demo applications, benchmark data collection (single- and multi-node), model training, evaluation report | cluster |
| apps, green | profiles the example applications; energy and carbon summary | cluster |
| dashboard | links the `hpcadv` command to `/usr/local/bin` and starts the dashboard on port 5000 | masternode |

Useful options: `--full` (larger data collection), `--time-budget SECONDS` (stop after a time, re-run to continue), `--skip-tests`, `--skip-apps`, `--manual-workers` (prints the commands to type on each worker if ssh is not possible),
`--only STEP` (one step), `--dry-run` (show the plan). Everything is logged in `logs/`.
**Only one machine, no SLURM:** `./run_all.sh --local`.

## Part 6 - Check that everything works (on `masternode`)
```bash
source .venv/bin/activate
hpcadv doctor --cluster        # every line [ OK ] and "doctor: everything works"; exit code 0
hpcadv status                  # SLURM: ON   nodes connected: 3/3
hpcadv versions --cluster      # every tool SAME on masternode, worknode1, worknode2, worknode3
hpcadv wizard                  # predict -> recommend -> run on SLURM -> actual vs predicted
```
If a line is `[FAIL]` or `[WARN]` the next line shows the command that fixes it.

## Part 7 - Use the dashboard
The dashboard listens on `127.0.0.1:5000` of `masternode` (it has **no login**, so it is not open to the network by default).
* Start it (if `run_all.sh` did not leave it running): `cd ~/hpc-ai-advisor-cluster && make run`
* From your own PC open an ssh tunnel and then the address in your browser:
  ```bash
  ssh -L 5000:127.0.0.1:5000 hpcuser@masternode        # keep this window open
  # browser: http://127.0.0.1:5000
  ```
* Or, only inside a trusted network: set `host` in the `[web]` section of `config/config.toml` to the address of `masternode`, restart, and open `http://192.168.1.10:5000`. For a permanent, secured service use `deploy/` (docs/14).

Pages: **Dashboard** (SLURM ON/OFF, nodes connected) - **Job advisor** (prediction first, then Run) - **Job page** (node used, "what is happening?", predicted vs actual) - **Cluster nodes** -
**My applications** (your own program) - **Green computing** - **Downloads** - **Versions** - **How to run**.
The default `[scheduler] mode` in `config/config.toml` is `slurm`, so jobs run on the real cluster; for one machine without SLURM use `./run_all.sh --local` (mode `local`).

## Part 8 - Troubleshooting
| Symptom | Cause | Fix |
|---|---|---|
| `Python >= 3.11 is required` | Ubuntu 22.04 default Python 3.10 | use Ubuntu 24.04 or install Python 3.11+ and re-run |
| `run as your normal user (not root)` | started with sudo | run as `hpcuser`: `./run_all.sh ...` |
| `SLURM is not reachable` / `sinfo` fails | slurmctld not running or munge key differs | Part 3; `sudo systemctl status slurmctld munge` |
| `cannot reach worknodeN by ssh` | no ssh key or wrong name | Part 2; or add `--manual-workers` |
| Worker setup: NFS mount fails | project not exported / firewall / wrong subnet | on masternode `sudo exportfs -v`; open the firewall; repeat with the correct `--subnet` |
| A worker shows NOT CONNECTED (dashboard, `hpcadv status`) | slurmd or munge stopped on it | on that worker `sudo systemctl restart munge slurmd`; on masternode `sudo scontrol update nodename=<node> state=resume` |
| `inval` / `down` node | slurm.conf CPUs or RealMemory larger than the machine, clock skew | compare with `slurmd -C`; `chronyc tracking`; check `/var/log/slurm/slurmd.log` |
| `hpcadv doctor --cluster`: versions DIFFERENT | different package versions | `bash scripts/sync_versions.sh` (asks the sudo password on each worker) |
| The page does not open from your PC | dashboard listens on 127.0.0.1 only | use the ssh tunnel of Part 7 |
| A job stays pending | see the diagnosis card on the job page | it names the reason and the action |
| `hpcadv: command not found` | link not created | from the project folder use `./hpcadv ...` or `sudo ln -sf "$PWD/hpcadv" /usr/local/bin/hpcadv` |

## Part 9 - Add another worker (example `worknode4`)
1. Prepare it as in Part 1 and Part 2, add it to `/etc/hosts` on all machines, install and register it in SLURM (Part 3, add a `NodeName=` line, `sudo scontrol reconfigure`).
2. Add the name to `worker_nodes` in `config/config.toml`.
3. On `masternode`: `./run_all.sh --subnet 192.168.1.0/24 --workers "worknode1 worknode2 worknode3 worknode4"` (finished steps are skipped).

## Part 10 - Permanent installation, backup, upgrade
`sudo bash deploy/install.sh` (service user, systemd service, pinned environment), nginx + TLS (`deploy/nginx-hpc-advisor.conf`), nightly `deploy/backup.sh`. Details: `docs/14_DEPLOYMENT_AND_PRODUCTION.md`.

## Part 11 - Try everything without the real cluster
On one Ubuntu machine: `sudo bash scripts/emulate_cluster_one_host.sh` creates a controller and three emulated workers (named worknode1-3); then `HPCADV_SCHEDULER=slurm ./hpcadv status`. It is for learning and testing only.
