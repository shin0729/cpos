"""Construct GPT-2 models and reproduce the L2 parameter-freezing regime."""

from transformers import AutoModelForCausalLM, GPT2Config


def freeze_layers(model, layers_to_unfreeze):
    """Freeze every parameter except those named in ``layers_to_unfreeze``.

    A missing or empty list leaves the entire model trainable, as required for
    the from-scratch L1 phase.
    """
    if not layers_to_unfreeze:
        print("No layers are selected - all layers will remain trainable")
        return model
    for name, param in model.named_parameters():
        if name not in layers_to_unfreeze:
            param.requires_grad = False
        else:
            print(f"- {name}")
    print('above layers are set to be trainable (and all other layers are frozen!)')
    return model


def init_model_fix(model_train, lm_config_dict, model_vocab_size, context_length,
                   eos_id, layers_to_unfreeze=None):
    """Initialize L1 from configuration or load and freeze the L1 model for L2.

    ``model_train=None`` selects random initialization. Otherwise the saved L1
    model is loaded without resizing and the configured L2 parameters remain
    trainable.
    """
    if not model_train:
        config = GPT2Config(
            vocab_size=model_vocab_size,
            n_ctx=context_length,
            n_positions=context_length,
            eos_token_id=eos_id,
            **lm_config_dict,
        )
        model = AutoModelForCausalLM.from_config(config)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_train)
        model = freeze_layers(model, layers_to_unfreeze)
    return model
