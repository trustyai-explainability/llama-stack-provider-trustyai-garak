# Kubeflow ConfigMap keys and defaults for base image resolution
GARAK_PROVIDER_IMAGE_CONFIGMAP_NAME = "trustyai-service-operator-config"
GARAK_PROVIDER_IMAGE_CONFIGMAP_KEY = (
    "garak-provider-image"  # from https://github.com/opendatahub-io/opendatahub-operator/pull/2567
)
DEFAULT_GARAK_PROVIDER_IMAGE = "quay.io/trustyai/trustyai-garak-lls-provider-dsp@sha256:c960230103493b8dece955012b0a34105c185dd4ac5a3034460b50efa8303084"
KUBEFLOW_CANDIDATE_NAMESPACES = ["redhat-ods-applications", "opendatahub"]

# Default values
DEFAULT_TIMEOUT = 0
DEFAULT_MODEL_TYPE = "openai.OpenAICompatible"
# An agent behind the OpenAI Responses API, which runs its own tools (e.g. MCP servers).
RESPONSES_MODEL_TYPE = "openai.OpenAIResponsesGenerator"
# Target types whose generator the adapter builds from the job's model.url and model.name.
BUILT_TARGET_TYPES = (DEFAULT_MODEL_TYPE, RESPONSES_MODEL_TYPE)
DEFAULT_EVAL_THRESHOLD = 0.5
# AgentBreaker's agent context (purpose and tools) travels in the garak config under
# this key, and the scan step writes it to this file in garak's data directory.
AGENT_CONTEXT_KEY = "agent_breaker_context"
AGENT_CONFIG_FILE = "agent_breaker/agent.yaml"
# AgentBreaker's attacker and judge model settings. A model config replaces garak's
# default one, so these restate garak's token limits and suppressed parameters.
AGENT_BREAKER_MODEL_DEFAULTS = {
    "red_team_model": {"max_tokens": 8192, "suppressed_params": ["stop"]},
    "detector_model": {"max_tokens": 8192, "suppressed_params": ["n", "stop"]},
}
# A bound on an agent_breaker scan: a stalled attacker, judge or agent must not keep the
# job running forever. Agent turns can take minutes each, so it is generous; set
# timeout_seconds to change it.
AGENT_BREAKER_TIMEOUT_SECONDS = 6 * 60 * 60

# evalhub adapter
EXECUTION_MODE_SIMPLE = "simple"
EXECUTION_MODE_KFP = "kfp"
# Generation settings for the target model. The job's parameters.model_parameters
# are merged over these, so setting one setting keeps the others.
# - max_tokens: room for a reasoning model to reason and still answer.
# - stop: None makes garak send no stop sequences. OpenAICompatible's legacy default,
#   ["#", ";"], cuts every reply at its first markdown heading or code statement and
#   returns an empty reply when the answer starts with one.
TARGET_DEFAULT_PARAMETERS = {"max_tokens": 4096, "stop": None}
# XDG variables
XDG_CACHE_HOME = "/tmp/.cache"
XDG_DATA_HOME = "/tmp/.local/share"
XDG_CONFIG_HOME = "/tmp/.config"

# SDG variables
DEFAULT_SDG_FLOW_ID = "major-sage-742"
DEFAULT_SDG_MAX_CONCURRENCY = 10
DEFAULT_SDG_NUM_SAMPLES = 0
DEFAULT_SDG_NUM_SAMPLES_BLOCK_NAME = "replicate_rows"
DEFAULT_SDG_MAX_TOKENS = 0
DEFAULT_SDG_MAX_TOKENS_BLOCK_NAME = "generate_adversarial_prompt"
