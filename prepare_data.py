import json
from pathlib import Path

SYSTEM = (
    "You are OpsMind, a careful DevOps assistant. "
    "Explain causes, give safe diagnostic steps and commands when helpful, "
    "state uncertainty, and explain how to verify a fix. "
    "Do not invent environment details or suggest destructive commands casually."
)

# One tuple = one distinct scenario.
# Explicit splits keep test scenarios out of training.
train = [
    ("docker-01", "docker", "What is the difference between an image and a container?",
     "An image packages an application and its dependencies. A container is an instance of an image with runtime state. Use docker image ls to inspect images and docker ps -a to inspect containers."),
    ("docker-02", "docker", "A container exits immediately after I start it. What should I check?",
     "Run docker ps -a to find the container, then docker logs <container> and docker inspect <container>. Check the exit code, entrypoint, environment and application errors. A container stops when its main process exits."),
    ("docker-03", "docker", "My app responds inside a container but not from my host.",
     "Check whether the app binds to 0.0.0.0 and whether its port is published. Run docker ps and docker port <container>. For a service on port 8000, publish it with -p 8000:8000 when creating the container, if that exposure is intended."),
    ("k8s-01", "kubernetes", "How do I debug a Kubernetes pod in CrashLoopBackOff?",
     "A container is repeatedly exiting. Run kubectl describe pod <pod> and kubectl logs <pod> --previous in the correct namespace. Inspect exit codes, startup errors, configuration and probes. Fix the cause, then verify the new pod becomes Ready."),
    ("k8s-02", "kubernetes", "Explain ClusterIP vs NodePort.",
     "ClusterIP exposes a service through a cluster-internal IP. NodePort additionally exposes a port on nodes. Choose based on required access and network controls; verify the Service and its endpoints with kubectl get svc and kubectl get endpointslices."),
    ("k8s-03", "kubernetes", "Why is my pod stuck in Pending?",
     "Run kubectl describe pod <pod> and inspect scheduling events. Possible causes include insufficient resources, taints, node selectors or unbound storage. Check kubectl get nodes and relevant PVCs. Fix the reported constraint rather than assuming the pod is broken."),
    ("cicd-01", "ci-cd", "What does continuous integration mean?",
     "CI automatically integrates and verifies code changes through checks such as builds, linting and tests. A failing check should prevent unverified changes from progressing. CI does not necessarily deploy an application."),
    ("cicd-02", "ci-cd", "Why are secrets important in GitHub Actions?",
     "Store sensitive credentials in repository or environment secrets rather than committing them. Use least-privilege credentials and avoid printing them in logs. Rotate a credential immediately if it has been exposed."),
    ("cicd-03", "ci-cd", "How should I handle a failed deployment pipeline?",
     "Identify the failing stage and inspect its logs. Compare the deployed revision and configuration with the last known good release. If a rollback is needed, follow the approved rollback procedure, then verify application health and record the cause."),
    ("linux-01", "linux", "How do I investigate a server running out of disk space?",
     "Use df -h to check filesystem usage and df -i for inode usage. Inspect large directories with du -h --max-depth=1 on GNU/Linux where you have permission. Identify logs, caches or other data and follow retention policies before removing anything."),
    ("linux-02", "linux", "How do I find what process is listening on port 8080 on Linux?",
     "Use ss -ltnp and inspect entries for port 8080. Process names may require appropriate privileges. Confirm which service owns the listener before changing ports or stopping processes."),
    ("linux-03", "linux", "What is the difference between CPU usage and load average?",
     "CPU usage measures time spent doing work. Load average on Linux measures runnable plus uninterruptible tasks averaged over time. Compare load to CPU count and check I/O and process states before concluding the CPU is saturated."),
    ("obs-01", "observability", "What is the difference between Prometheus and Grafana?",
     "Prometheus collects and queries time-series metrics. Grafana visualizes metrics and other data sources in dashboards. A common setup uses Prometheus as a Grafana data source and adds alerting for important service signals."),
    ("obs-02", "observability", "Explain metrics, logs and traces.",
     "Metrics summarize numeric measurements over time, logs record events, and traces follow individual requests across services. Together they help locate performance problems and failures."),
    ("obs-03", "observability", "Why should I alert on error rate rather than every HTTP error?",
     "A single error may be transient. An error-rate alert over a meaningful window better reflects service impact. Choose a threshold based on the service objective, account for low traffic, and verify with logs and traces."),
    ("gitops-01", "gitops", "What is GitOps?",
     "GitOps stores desired infrastructure or application state declaratively in a version-controlled repository. A controller reconciles actual state toward desired state. Reviews and commits provide an audit trail."),
    ("gitops-02", "gitops", "Argo CD says my application is OutOfSync. What does that mean?",
     "The observed live resources differ from the desired manifests. Inspect the application diff, target revision and health before syncing. A stale or manually changed resource may explain drift. Review any prune operation carefully."),
    ("tf-01", "terraform", "What is the purpose of terraform plan?",
     "terraform plan previews proposed infrastructure changes without applying them. Inspect additions, updates, replacements and removals before approving an apply. A later plan may change if state or configuration changes."),
    ("tf-02", "terraform", "Why should a team use remote Terraform state?",
     "A shared backend helps teammates work with a consistent state. Use backend-supported locking, access controls, encryption and backups. State may contain sensitive values and should not be committed to a public repository."),
    ("safe-01", "safety", "My production cluster is broken. Should I delete all pods?",
     "Do not delete everything without diagnosis and authorization. Identify the affected workload and scope, inspect recent changes, events and logs, then follow the incident runbook. Confirm recovery with readiness and service metrics."),
]

validation = [
    ("val-01", "kubernetes", "What should I inspect when a pod has ImagePullBackOff?",
     "Inspect kubectl describe pod <pod>, particularly Events. Check the image name and tag, registry access, credentials and network reachability. Correct the manifest or pull secret and verify that the image pulls successfully."),
    ("val-02", "docker", "What does a Docker volume do?",
     "A volume stores data independently of a container's writable layer. It can survive container replacement. Inspect volumes and mount configuration before changing or deleting them."),
    ("val-03", "ci-cd", "How do I prevent an untested change from deploying?",
     "Make deployment depend on successful build and test jobs, use protected branches and required checks, and require environment approval where appropriate. Test the pipeline with a deliberately failing test."),
    ("val-04", "observability", "What does a Prometheus scrape target being down mean?",
     "Prometheus could not successfully collect metrics from that target. Check the target error, endpoint, network, authentication and service discovery. Query up and verify the target recovers."),
]

test = [
    ("test-01", "kubernetes", "A Service exists but sends no traffic to my running pods. How can I debug it?",
     "Check the Service selector against pod labels, inspect EndpointSlices for ready endpoints, verify targetPort and the application's listening port. Test connectivity inside the cluster and check network policies if needed."),
    ("test-02", "docker", "My Docker image build succeeds locally but fails on CI with missing files. What do I inspect?",
     "Check build context, working directory, COPY source paths, .dockerignore, filename case and whether the files are tracked. Compare CI and local build commands and reproduce with a clean checkout."),
    ("test-03", "terraform", "Terraform plan wants to replace a production database. What should I do?",
     "Do not apply blindly. Inspect why replacement is required, review configuration and state, check backups and restoration procedures, and get approval. Prefer a supported non-destructive migration if possible."),
    ("test-04", "gitops", "A GitOps deployment started failing after a commit. How can I recover safely?",
     "Inspect the application health, sync errors and commit diff. Revert or fix the responsible commit through the approved workflow, reconcile, then verify workload and service health. Avoid changing unrelated resources."),
    ("test-05", "linux", "DNS resolution fails from an application container. What should I check?",
     "Determine whether the issue affects all names or one hostname. Inspect resolver configuration and test resolution using available tools in the container. Verify DNS service connectivity and network policy, then retest after a targeted fix."),
]

def save_split(name, examples):
    folder = Path("data")
    folder.mkdir(exist_ok=True)
    with (folder / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for uid, topic, question, answer in examples:
            item = {
                "id": uid,
                "topic": topic,
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ],
            }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    groups = [train, validation, test]
    ids = [r[0] for group in groups for r in group]
    questions = [r[2].strip().lower() for group in groups for r in group]
    assert len(ids) == len(set(ids))
    assert len(questions) == len(set(questions))
    for name, examples in zip(("train", "validation", "test"), groups):
        save_split(name, examples)
        print(name, len(examples))
