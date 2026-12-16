"""Explicit execution profiles; keep rollout/epochs/effective minibatches fixed."""

PROFILES = {
    'checkpointed': {'chunk':16, 'checkpointing':True, 'microbatch':0},
    'throughput': {'chunk':128, 'checkpointing':False, 'microbatch':128},
}


def configure_memory_profile(configuration, profile):
    if profile not in PROFILES:
        raise ValueError(f'Unknown visual memory profile: {profile}')
    if configuration['models']['policy'].get('policy_variant') not in (
            'vtp_visual_pos_aux','vtp_weighted_concat_visual_pos_aux'):
        raise ValueError('Visual memory profiles apply only to VisualPosAux tasks')
    settings=PROFILES[profile]
    configuration['models']['policy'].update(visual_chunk_size=settings['chunk'],
        visual_gradient_checkpointing=settings['checkpointing'])
    configuration['agent'].update(update_microbatch_size=settings['microbatch'],
                                   visual_memory_profile=profile)
