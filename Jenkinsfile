// artlair/vllm-backport's fleet image build: the fork's vLLM CUDA image into
// the homelab zot registry (zot.lan / zot.apps.lan, the in-cluster registry).
//
// This replaces the repo's publish.yml workflow and its ARC `vllm-build` scale
// set. The build is the same one: DinD with docker buildx, sm86 only, the same
// build args, the same push through the k8s-w-5.lan:5000 front door with the
// buildx-push retries and the docker-push fallback, and the same smoke check.
//
// Where the ARC shape went: the agent pod is the `vllm-build` label (artlair/
// jenkins chart: 16 vCPU / 56Gi, pinned to k8s-w-5, /var/lib/docker on the
// persistent /var/lib/longhorn/vllm-build-cache scratch), so the layer cache,
// tens of GiB of it, survives across builds the same way. The buildkit config
// is in the agent image (/etc/buildkit/buildkitd.toml); its 140 GiB GC cap
// exists because the scratch shares the node's Longhorn disk with the
// registry replicas: see docs/incidents/2026-11-01-zot-registry-outage.md in
// homelab-gitops.
//
// The workflow's `if: github.repository == ...` gate has no equivalent because
// it has nothing to do here: Jenkins only ever builds this repo's own branches,
// so a fork of the fork cannot reach the registry.
//
// Manual by design: a 20 GB image per push is too heavy for branch automation.
// The build therefore runs only when PUBLISH is set ("Build with Parameters"),
// and the `NAME` parameter is the workflow's dispatch input: the image lane
// under zot.lan/vllm-backport/, which names the branch's lane (dsv41, glm53...).
pipeline {
    // No pipeline-level agent: an idle run (PUBLISH off) takes no agent at
    // all, and the publish stage starts its fat pod itself, inside the lane
    // lock.
    agent none
    options {
        timestamps()
        disableConcurrentBuilds()
        buildDiscarder(logRotator(numToKeepStr: '20'))
    }
    parameters {
        booleanParam(name: 'PUBLISH',
                     defaultValue: false,
                     description: 'Build and push the image. Off means the run takes no build pod.')
        string(name: 'NAME',
               defaultValue: 'glm53',
               description: 'Image lane under zot.lan/vllm-backport/, matching the branch: dsv41, glm53...')
    }
    stages {
        stage('publish') {
            steps {
                script {
                    if (!params.PUBLISH) {
                        echo "PUBLISH is off: nothing built, no build pod. To push an image, Build with Parameters with PUBLISH set and NAME set to this branch lane (now: ${params.NAME ?: 'glm53'})."
                    } else {
                        // Order matters. Declarative enters a stage's `options`
                        // and `agent` before its `when` unless `beforeOptions`/
                        // `beforeAgent` say otherwise, so an idle run took the
                        // lane lock and provisioned the fat pod just to skip
                        // the stage. Here the wait and the pod are explicit: no
                        // pod and no lock unless PUBLISH is on, and the lock
                        // always precedes the pod, so a second lane queues
                        // without one and never parks in the entrypoint flock,
                        // where the kubernetes plugin would delete it after
                        // 1000s without a connection. The entrypoint flock
                        // stays as the backstop that does not depend on this
                        // file.
                        lock('vllm-build-cache') {
                            node('vllm-build') {
                                // The workflow's timeout-minutes: 300, with
                                // room; inside the lock and node so a queued
                                // lane keeps its full build budget while
                                // waiting for vllm-build-cache. The pod's
                                // activeDeadlineSeconds (21600s) is the outer
                                // bound once the pod starts.
                                timeout(time: 330, unit: 'MINUTES') {
                                    def scmVars = checkout scm
                                    withEnv(["GIT_COMMIT=${scmVars?.GIT_COMMIT ?: ''}"]) {
                                        sh '''#!/bin/sh
                        set -eu
                        : "${GIT_COMMIT:?GIT_COMMIT must be set}"
                        SHA=$(printf %s "$GIT_COMMIT" | cut -c1-9)
                        : "${SHA:?SHA must be non-empty}"
                        IMG="k8s-w-5.lan:5000/vllm-backport/${NAME}:${SHA}-serve"

                        # The registry cache needs a buildx driver that can export
                        # it (the default docker driver cannot). The builder config
                        # is the agent image one, /etc/buildkit/buildkitd.toml:
                        # plain HTTP to both zot names, and the 140 GiB layer-cache
                        # cap with the disk sum it comes from. At 40 GiB the GC
                        # evicted the compiled CUDA layer and the ccache mount after
                        # every build, so every rebuild recompiled csrc (~30 min).
                        #
                        # Recreate the builder container each run so the current
                        # config always applies. Its state volume is named after the
                        # builder and survives docker rm -f, which is how the cache
                        # persists; docker buildx rm would delete it.
                        docker rm -f buildx_buildkit_zotbuilder0 >/dev/null 2>&1 || true
                        docker buildx create --use --name zotbuilder \
                          --driver-opt network=host \
                          --config /etc/buildkit/buildkitd.toml >/dev/null
                        docker buildx inspect --bootstrap zotbuilder >/dev/null 2>&1

                        # sm86 only: every fleet GPU (RTX 3090, A6000) is SM86, and
                        # the upstream sm80/sm89 matrix would triple build time for
                        # hardware nobody here runs.
                        #
                        # Push hardened: buildkit chunked blob uploads trip zot
                        # upload-session range checks now and then (the buildx
                        # daemon talks to the registry directly, through
                        # k8s-w-5.lan:5000 like the docker push fallback), so retry
                        # the --push, then fall back to loading the image into the
                        # daemon and docker push. The rebuild after a failed push
                        # comes from the local cache.
                        # --provenance/--sbom off: buildx attestation manifests make
                        # the image an OCI index that zot rejects with 415, and the
                        # docker-push fallback inherits one when the image is
                        # loaded.
                        build_args() {
                          printf '%s\n' \
                            --file docker/Dockerfile \
                            --target vllm-openai-ray \
                            --build-arg torch_cuda_arch_list=8.6 \
                            --build-arg "max_jobs=$(nproc)" \
                            --build-arg nvcc_threads=1 \
                            "$@"
                        }
                        push_ok=0
                        for i in 1 2 3; do
                          if docker buildx build --provenance=false --sbom=false \
                            $(build_args --tag "${IMG}" --push) .
                          then push_ok=1; break; fi
                          echo "buildx push attempt ${i} failed"; sleep 60
                        done
                        if [ "${push_ok}" != "1" ]; then
                          echo "falling back to docker push via the daemon"
                          docker buildx build --provenance=false --sbom=false \
                            $(build_args --load --tag "${IMG}") .
                          for i in 1 2 3; do
                            if docker push "${IMG}"; then push_ok=1; break; fi
                            echo "docker push attempt ${i} failed"; sleep 60
                          done
                        fi
                        [ "${push_ok}" = "1" ]

                        echo "pushed ${IMG} (pullable as zot.lan/vllm-backport/${NAME}:${SHA}-serve)"

                        # Smoke check on the same pod: the tag answers from the
                        # registry front door a client uses.
                        curl -sk "https://zot.lan/v2/vllm-backport/${NAME}/tags/list" | grep -o "${SHA}-serve"
                                        '''
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
