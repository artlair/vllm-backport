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
// persistent /var/lib/longhorn/vllm-build-cache scratch), hundreds of MB of
// layer cache survive across builds the same way, and the buildkit GC cap
// stays at 140 GiB because the scratch shares the node's Longhorn disk with
// the registry replicas: see docs/incidents/2026-11-01-zot-registry-outage.md
// in homelab-gitops.
//
// Manual by design: a 20 GB image per push is too heavy for branch automation.
// The build therefore runs only when PUBLISH is set ("Build with Parameters"),
// and the `NAME` parameter is the workflow's dispatch input: the image lane
// under zot.lan/vllm-backport/ (one per branch/model lane, e.g. dsv41, glm53).
pipeline {
    // The one lane with the fat footprint and the persistent cache.
    agent { label 'vllm-build' }
    options {
        timestamps()
        // The workflow's timeout-minutes: 300, with room; the pod's own
        // activeDeadlineSeconds is the outer bound.
        timeout(time: 330, unit: 'MINUTES')
        disableConcurrentBuilds()
        buildDiscarder(logRotator(numToKeepStr: '20'))
        // Every lane shares one dockerd root on the agent, and only one build
        // may hold it. Pipeline-level, not in `steps`: this way the build
        // queues here and no pod is created (and left waiting) until the
        // scratch is free. The image's entrypoint flocks it too, as the
        // backstop that does not depend on this file.
        lock('vllm-build-cache')
    }
    parameters {
        booleanParam(name: 'PUBLISH',
                     defaultValue: false,
                     description: 'Build and push the image. Off means the build is a no-op.')
        string(name: 'NAME',
               defaultValue: 'glm53',
               description: 'Image lane under zot.lan/vllm-backport/ (branch/model lane)')
    }
    stages {
        stage('idle') {
            when { expression { !params.PUBLISH } }
            steps {
                echo "PUBLISH is off: nothing built. Re-run with Build with Parameters, PUBLISH set, to push an image."
            }
        }
        stage('build and push') {
            when { expression { params.PUBLISH } }
            steps {
                sh '''#!/bin/sh
                    set -eu
                    NAME="$NAME"
                    SHA=$(printf %s "$GIT_COMMIT" | cut -c1-9)
                    IMG="k8s-w-5.lan:5000/vllm-backport/${NAME}:${SHA}-serve"

                    # The registry cache needs a buildx driver that can
                    # export it (the default docker driver cannot). The
                    # builder config is the agent image's
                    # (/etc/buildkit/buildkitd.toml): plain HTTP to both
                    # zot names, and the 140 GiB layer-cache cap with the
                    # disk sum it comes from. At 40 GiB the GC evicted the
                    # compiled CUDA layer and the ccache mount after every
                    # build, so every rebuild recompiled csrc (~30 min).
                    # Recreate the builder container each run so the current
                    # toml always applies. Its state volume is named after
                    # the builder and survives docker rm -f, which is how
                    # the cache persists; docker buildx rm would delete it.
                    docker rm -f buildx_buildkit_zotbuilder0 >/dev/null 2>&1 || true
                    docker buildx create --use --name zotbuilder \
                      --driver-opt network=host \
                      --config /etc/buildkit/buildkitd.toml >/dev/null
                    docker buildx inspect --bootstrap zotbuilder >/dev/null 2>&1

                    # sm86 only: the fleet's GPUs (RTX 3090, A6000) are all
                    # SM86, and the upstream sm80/sm89 matrix would triple
                    # build time for hardware nobody here runs.
                    #
                    # Push hardened: buildkit's chunked blob uploads through
                    # Traefik occasionally trip zot's upload-session range
                    # checks, so retry the --push, then fall back to loading
                    # the image into the daemon and docker push. The rebuild
                    # after a failed push comes from the local cache.
                    # --provenance/--sbom off: buildx's attestation
                    # manifests make the image an OCI index that zot rejects
                    # with 415, and the docker-push fallback inherits one
                    # when the image is loaded.
                    push_ok=0
                    for i in 1 2 3; do
                      if docker buildx build \
                        --provenance=false --sbom=false \
                        --file docker/Dockerfile \
                        --target vllm-openai-ray \
                        --build-arg torch_cuda_arch_list="8.6" \
                        --build-arg max_jobs="$(nproc)" \
                        --build-arg nvcc_threads=1 \
                        --tag "${IMG}" \
                        --push \
                        .
                      then push_ok=1; break; fi
                      echo "buildx push attempt ${i} failed"; sleep 60
                    done
                    if [ "${push_ok}" != "1" ]; then
                      echo "falling back to docker push via the daemon"
                      docker buildx build --provenance=false --sbom=false \
                        --file docker/Dockerfile --target vllm-openai-ray \
                        --build-arg torch_cuda_arch_list="8.6" \
                        --build-arg max_jobs="$(nproc)" --build-arg nvcc_threads=1 \
                        --load --tag "${IMG}" .
                      for i in 1 2 3; do
                        if docker push "${IMG}"; then push_ok=1; break; fi
                        echo "docker push attempt ${i} failed"; sleep 60
                      done
                    fi
                    [ "${push_ok}" = "1" ]

                    echo "pushed ${IMG} (pullable as zot.lan/vllm-backport/${NAME}:${SHA}-serve)"
                '''
            }
        }
        stage('smoke check') {
            when { expression { params.PUBLISH } }
            steps {
                sh '''#!/bin/sh
                    set -eu
                    SHA=$(printf %s "$GIT_COMMIT" | cut -c1-9)
                    curl -sk "https://zot.lan/v2/vllm-backport/${NAME}/tags/list" | grep -o "${SHA}-serve"
                '''
            }
        }
    }
}
