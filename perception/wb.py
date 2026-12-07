"""Optional Weights & Biases logging placeholder (disabled unless --wandb is passed).

Set WANDB_API_KEY in your environment if enabling --wandb; no credentials are stored here.
"""
_RUN = None


def add_args(ap):
    ap.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    ap.add_argument("--wandb-project", default="rage-vla", help="W&B project name")


def init(args, name: str, config: dict, rid=None):
    global _RUN
    if not getattr(args, "wandb", False):
        return None
    import wandb

    _RUN = wandb.init(project=getattr(args, "wandb_project", "rage-vla"), name=name, config=config, id=rid, resume="allow" if rid else None)
    return _RUN


def log(metrics: dict, step: int | None = None):
    if _RUN is not None:
        _RUN.log(metrics, step=step)


def finish(summary: dict | None = None):
    if _RUN is not None:
        if summary:
            _RUN.summary.update(summary)
        _RUN.finish()
