"""Imported automatically by Python when hooks/ is on PYTHONPATH."""
import os
if os.environ.get("COMPOSE_LORA_OPERATOR", "additive") != "additive":
    from adapter_ops.peft_bridge import install
    install()
