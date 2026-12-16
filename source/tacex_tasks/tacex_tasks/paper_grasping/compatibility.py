"""Exact source migrations for registered paper experiment implementations.

Each historical and successor source digest must match a registered transition.
Task/reward versions are checked separately: provenance compatibility never
permits loading a policy into a different reward protocol.
"""

BEFORE_P_OPTIMIZATION = {
    "source/tacex_tasks/tacex_tasks/paper_grasping/__init__.py": "7820895bc0f0fff7c896ba243ba775a74dc0b3e6cb971f18330ee9e64fc83d01",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/__init__.py": "136bbb4cdfaf2127b7501bb6d918dd4bb347bf1be40ba05de3470458d92c7861",
    "source/tacex_tasks/tacex_tasks/paper_grasping/artifacts.py": "6efe911e014cca719a29ca054c6f250e0aaa070c7b38a4dc05c275eb07bff494",
    "source/tacex_tasks/tacex_tasks/paper_grasping/bbox.py": "70dc4236ddc5b77411fb0a7360f4714e01489f34061b6c92e8273bbd16b16075",
    "source/tacex_tasks/tacex_tasks/paper_grasping/control.py": "2e6cd68e0733308cee569919dcff517ebff272aa950f2db2e9207b9354a5db3e",
    "source/tacex_tasks/tacex_tasks/paper_grasping/encoders.py": "97900ea2655ae05c3f44de291521915eaf257f684b77336f94c5f4a15b581415",
    "source/tacex_tasks/tacex_tasks/paper_grasping/env.py": "72180538b0611ecb4a9a47fe9c5915bdb077c88377aafa0b11933fc5c8bee2d0",
    "source/tacex_tasks/tacex_tasks/paper_grasping/evaluation.py": "16d9cc3d0cb97918befee5969231c8aeee670ffaf8c4cc0183d7fb955ee30ab3",
    "source/tacex_tasks/tacex_tasks/paper_grasping/fusion.py": "a12a59ee1961e6df54f80ea2e719ea8c453ba8488b24926810c38f37de4d5f52",
    "source/tacex_tasks/tacex_tasks/paper_grasping/models.py": "0c0b31caba0f0395481f77a0416f04a517740bbdb78e742925a3c1ac031a4bec",
    "source/tacex_tasks/tacex_tasks/paper_grasping/occlusion.py": "964108c039653e57587d0bbbf4fac8fe556d84928510db3fb802ab81fa986af9",
    "source/tacex_tasks/tacex_tasks/paper_grasping/ppo.py": "0582ee56a9c54dc387f557e6aad8d6c6bd7061fbb624d22def2d01aafc13368e",
    "source/tacex_tasks/tacex_tasks/paper_grasping/protocol.py": "01e19c73d19fa2ce8d17e0e36505e3c6479d009d5444684ebd975fae4e94dda5",
    "source/tacex_tasks/tacex_tasks/paper_grasping/runtime.py": "05148cddff5a136a9c5c71ae0172e75d3034ad9e49d81914a69df14cb3337b38",
    "source/tacex_tasks/tacex_tasks/paper_grasping/scene.py": "3373fb4923d28ecaf4007ad6c32318acd47e6cdd508749cc821c0c9bdf9637bf",
    "source/tacex_tasks/tacex_tasks/paper_grasping/state.py": "c4c4e8a7a4b70af549f9a34e19facbdfd79370253502101e4ad9eed2b9264be5",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_p.yaml": "64f677b0a0b90e5b825f5a76e5803442fe711ec8428a7ea8d51da34409d214d6",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_tp.yaml": "751a97b394a069b0d9ed7c3eb5848a6d02b0df266bb3a6511b7b7a3455c4a5b6",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vp.yaml": "0e137d61a5a5302d78cc7e1cbf91d5c451821cf993bfe437702e239190099781",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vtp.yaml": "b59e84705e23258aac6a7e9e1ebb64614c6f302e9e9c24326f8adf41172b2852",
    "scripts/paper_grasping/_bootstrap.py": "906b809d0a3eb80d5f66bc74a98eb51f359b2a47bc368c475495b0d7d37da6e8",
    "scripts/paper_grasping/evaluate_800.py": "b08c70d829833f57dfbf17acaa6cc00d040db84e1768feeebc7873ff7c1f02cb",
    "scripts/paper_grasping/prepare_occlusion.py": "989de0f4bee174ddade56b83d65788109207b2e14c1b79fae6f28dd6e0cceac7",
    "scripts/paper_grasping/smoke.py": "2211c489beef8309afb2f59231ba38fbc44afe50a0fc032cb1d12db6cffd11df",
    "scripts/paper_grasping/train.py": "4d0339e9802a173cd5bf6d485d50b89322d6f5c9e41e7505ddcbfa9ced585cc8",
    "scripts/paper_grasping/train_occlusion_predictor.py": "e27c78d0a2b6168b2668e9cae46219efa13b078f610a71ebd30a7d48ea173748"
}

AFTER_P_OPTIMIZATION = {'scripts/paper_grasping/_bootstrap.py': '906b809d0a3eb80d5f66bc74a98eb51f359b2a47bc368c475495b0d7d37da6e8',
 'scripts/paper_grasping/evaluate_800.py': 'ca5285ea532156ab0a0999f17ed8be28a8c2cb30a17162a3c760d6bdca5e1db8',
 'scripts/paper_grasping/prepare_occlusion.py': 'c0001fad7d28af23115734a888640d5a8f72f8706e99b3f2da443aea66001f08',
 'scripts/paper_grasping/smoke.py': '232802ba1e6d667b2dd2144e31dd22b2393eecc67de155ac40fb79d41b992a31',
 'scripts/paper_grasping/train.py': '21e005d68bfff6c557fa19a089fe581c8a06d43dd7321942d22d2092698ac5fa',
 'scripts/paper_grasping/train_occlusion_predictor.py': 'e27c78d0a2b6168b2668e9cae46219efa13b078f610a71ebd30a7d48ea173748',
 'source/tacex_tasks/tacex_tasks/paper_grasping/__init__.py': '7820895bc0f0fff7c896ba243ba775a74dc0b3e6cb971f18330ee9e64fc83d01',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/__init__.py': '136bbb4cdfaf2127b7501bb6d918dd4bb347bf1be40ba05de3470458d92c7861',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_p.yaml': '64f677b0a0b90e5b825f5a76e5803442fe711ec8428a7ea8d51da34409d214d6',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_tp.yaml': '751a97b394a069b0d9ed7c3eb5848a6d02b0df266bb3a6511b7b7a3455c4a5b6',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vp.yaml': '0e137d61a5a5302d78cc7e1cbf91d5c451821cf993bfe437702e239190099781',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vtp.yaml': 'b59e84705e23258aac6a7e9e1ebb64614c6f302e9e9c24326f8adf41172b2852',
 'source/tacex_tasks/tacex_tasks/paper_grasping/artifacts.py': 'e86facb50b9e625a95d97cc6791f88475e5a46ddd116d4b5e22f5f0d913a8f51',
 'source/tacex_tasks/tacex_tasks/paper_grasping/bbox.py': '70dc4236ddc5b77411fb0a7360f4714e01489f34061b6c92e8273bbd16b16075',
 'source/tacex_tasks/tacex_tasks/paper_grasping/control.py': '2e6cd68e0733308cee569919dcff517ebff272aa950f2db2e9207b9354a5db3e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/encoders.py': '2ef43f386717f027908a02f50186ef8b320c811c43ab5f7d15da6433c7e585e3',
 'source/tacex_tasks/tacex_tasks/paper_grasping/env.py': 'd506de9a427558c0077222c1dcbe20bb00790475a9fe99f0408a8aa6d2eab12f',
 'source/tacex_tasks/tacex_tasks/paper_grasping/evaluation.py': '16d9cc3d0cb97918befee5969231c8aeee670ffaf8c4cc0183d7fb955ee30ab3',
 'source/tacex_tasks/tacex_tasks/paper_grasping/fusion.py': 'a12a59ee1961e6df54f80ea2e719ea8c453ba8488b24926810c38f37de4d5f52',
 'source/tacex_tasks/tacex_tasks/paper_grasping/models.py': '0c0b31caba0f0395481f77a0416f04a517740bbdb78e742925a3c1ac031a4bec',
 'source/tacex_tasks/tacex_tasks/paper_grasping/occlusion.py': '964108c039653e57587d0bbbf4fac8fe556d84928510db3fb802ab81fa986af9',
 'source/tacex_tasks/tacex_tasks/paper_grasping/ppo.py': '0582ee56a9c54dc387f557e6aad8d6c6bd7061fbb624d22def2d01aafc13368e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/protocol.py': '01e19c73d19fa2ce8d17e0e36505e3c6479d009d5444684ebd975fae4e94dda5',
 'source/tacex_tasks/tacex_tasks/paper_grasping/runtime.py': '475595dc7d18daf75be6be0da2089026e3ebe810cadfb9dfa2b8aa6a6e7e05f6',
 'source/tacex_tasks/tacex_tasks/paper_grasping/scene.py': 'e64f144f2bc033100d234601f9663ae674a4f9841fa6fb9b4400009f37ca7919',
 'source/tacex_tasks/tacex_tasks/paper_grasping/state.py': 'c4c4e8a7a4b70af549f9a34e19facbdfd79370253502101e4ad9eed2b9264be5'}

SELF_PATH = "source/tacex_tasks/tacex_tasks/paper_grasping/compatibility.py"

BEFORE_WIDE150 = {
    "source/tacex_tasks/tacex_tasks/paper_grasping/__init__.py": "a8dfd24bfd70325b81fc1e404792790d3e3c1da943c6ce8715569e988f1d16b2",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/__init__.py": "136bbb4cdfaf2127b7501bb6d918dd4bb347bf1be40ba05de3470458d92c7861",
    "source/tacex_tasks/tacex_tasks/paper_grasping/artifacts.py": "4b8d2a38e3f281ac0df387b92801c619c4f96ad52606f5948392e11048958549",
    "source/tacex_tasks/tacex_tasks/paper_grasping/bbox.py": "70dc4236ddc5b77411fb0a7360f4714e01489f34061b6c92e8273bbd16b16075",
    "source/tacex_tasks/tacex_tasks/paper_grasping/compatibility.py": "f797c5cc741f7e7455458a316488e71ee7545fac75f563ef83480790063fffaf",
    "source/tacex_tasks/tacex_tasks/paper_grasping/control.py": "2e6cd68e0733308cee569919dcff517ebff272aa950f2db2e9207b9354a5db3e",
    "source/tacex_tasks/tacex_tasks/paper_grasping/encoders.py": "6eb27b605daf36d6ac9a9ce1c352b30060c337919a78c84cf09d5dd318a02f4e",
    "source/tacex_tasks/tacex_tasks/paper_grasping/env.py": "0adea6ebec89a4451e478ebe1ee14ee41180319f64a933b403203b6863973246",
    "source/tacex_tasks/tacex_tasks/paper_grasping/evaluation.py": "39cbbfb193e709f0a3e4550d38423c98f4d871b6bf022c58c0fe97d101df4532",
    "source/tacex_tasks/tacex_tasks/paper_grasping/fusion.py": "a12a59ee1961e6df54f80ea2e719ea8c453ba8488b24926810c38f37de4d5f52",
    "source/tacex_tasks/tacex_tasks/paper_grasping/models.py": "291da5fea7d54d2b6739f168f2195569b6c12f546eafed1fa7453ba4500bf294",
    "source/tacex_tasks/tacex_tasks/paper_grasping/occlusion.py": "56c686700785736f06744a892c8594bb4fae6e1dd02880c04e2afae4ec681981",
    "source/tacex_tasks/tacex_tasks/paper_grasping/ppo.py": "3d035285f86d5ca93eb23d9574ab654548aa970fe4c443eea84b13c7842bacf9",
    "source/tacex_tasks/tacex_tasks/paper_grasping/protocol.py": "41fe24561116892cdc0d551ebfb12a8897f63cc09321e34343fdbcbcede4bdb5",
    "source/tacex_tasks/tacex_tasks/paper_grasping/runtime.py": "bbec4157143efcf1e2c03b3ce2c9f0b8c86928ef64e5a7c977e7f517b6b4874a",
    "source/tacex_tasks/tacex_tasks/paper_grasping/scene.py": "a8cd2bdad837e349135e6f5910c92ccd242b0ade2684a094cb7a65639f19f36f",
    "source/tacex_tasks/tacex_tasks/paper_grasping/state.py": "4ad17308705ab48a34041c18457fbdce2be78a883cde73e40a5a9a246844991d",
    "source/tacex_tasks/tacex_tasks/paper_grasping/trajectory.py": "06a98f6fb9f68e812517774b6c4a3685f1b65859e7c1d0b9e7b142d7eaf2ca47",
    "source/tacex_tasks/tacex_tasks/paper_grasping/trajectory_analysis.py": "61868887485d162fe7c2500a463971025338b68f8ec92250e4f9f79642a97642",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_p.yaml": "64f677b0a0b90e5b825f5a76e5803442fe711ec8428a7ea8d51da34409d214d6",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_tp.yaml": "751a97b394a069b0d9ed7c3eb5848a6d02b0df266bb3a6511b7b7a3455c4a5b6",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vp.yaml": "0e137d61a5a5302d78cc7e1cbf91d5c451821cf993bfe437702e239190099781",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vtp.yaml": "b59e84705e23258aac6a7e9e1ebb64614c6f302e9e9c24326f8adf41172b2852",
    "scripts/paper_grasping/_bootstrap.py": "17b512e8dd3826eb5eb22e96e1811cb1a8deca1c5d49bd0f599e2f6bc6d64bc1",
    "scripts/paper_grasping/analyze_trajectories.py": "984c8236a2a039b049bee26994e0c44e5d303426ea3f3d1489ceede4ee21a73a",
    "scripts/paper_grasping/evaluate_800.py": "1690b66b3438096c410b050a464063dcc137361c691d167f7d7ea7fa3f14e1f4",
    "scripts/paper_grasping/prepare_occlusion.py": "875a826a1e0a756d651930a9c38164b9e4daa6770f7e3d9b8eaef42f06cf209b",
    "scripts/paper_grasping/smoke.py": "33e722feae7cd44c4e28333038b2c748af366c7d3b2391b821d659137e16b1a9",
    "scripts/paper_grasping/train.py": "dc512f46c5f5064fe120dc9ea312a84129d2aa966919ead1f9f0dc142a2c6edb",
    "scripts/paper_grasping/train_occlusion_predictor.py": "3ae240696fe44c5ea158a1dd78699e8b86cdbdcd4bd713560cf575a6d1f6f368"
}

AFTER_WIDE150 = {
    "source/tacex_tasks/tacex_tasks/paper_grasping/__init__.py": "949894f9e938ee3cdd810439cc947b3087827b92ef0b9ae7de7ad12c7bde1422",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/__init__.py": "136bbb4cdfaf2127b7501bb6d918dd4bb347bf1be40ba05de3470458d92c7861",
    "source/tacex_tasks/tacex_tasks/paper_grasping/artifacts.py": "4b8d2a38e3f281ac0df387b92801c619c4f96ad52606f5948392e11048958549",
    "source/tacex_tasks/tacex_tasks/paper_grasping/bbox.py": "70dc4236ddc5b77411fb0a7360f4714e01489f34061b6c92e8273bbd16b16075",
    "source/tacex_tasks/tacex_tasks/paper_grasping/control.py": "2e6cd68e0733308cee569919dcff517ebff272aa950f2db2e9207b9354a5db3e",
    "source/tacex_tasks/tacex_tasks/paper_grasping/encoders.py": "6eb27b605daf36d6ac9a9ce1c352b30060c337919a78c84cf09d5dd318a02f4e",
    "source/tacex_tasks/tacex_tasks/paper_grasping/env.py": "e9db3fa34cea56b8851e161c6f4db1aff3a062fcb7899ccb5392d4c2f5b950b9",
    "source/tacex_tasks/tacex_tasks/paper_grasping/evaluation.py": "91f4bb6f60ab952d193cbf5351e18e2f695b405fb3e84259327f4b7cd620b931",
    "source/tacex_tasks/tacex_tasks/paper_grasping/fusion.py": "a12a59ee1961e6df54f80ea2e719ea8c453ba8488b24926810c38f37de4d5f52",
    "source/tacex_tasks/tacex_tasks/paper_grasping/models.py": "291da5fea7d54d2b6739f168f2195569b6c12f546eafed1fa7453ba4500bf294",
    "source/tacex_tasks/tacex_tasks/paper_grasping/occlusion.py": "56c686700785736f06744a892c8594bb4fae6e1dd02880c04e2afae4ec681981",
    "source/tacex_tasks/tacex_tasks/paper_grasping/ppo.py": "3d035285f86d5ca93eb23d9574ab654548aa970fe4c443eea84b13c7842bacf9",
    "source/tacex_tasks/tacex_tasks/paper_grasping/protocol.py": "32e243d617796b707f36193f5a40351e4243d96f84b61af1f05260415557f961",
    "source/tacex_tasks/tacex_tasks/paper_grasping/runtime.py": "bbec4157143efcf1e2c03b3ce2c9f0b8c86928ef64e5a7c977e7f517b6b4874a",
    "source/tacex_tasks/tacex_tasks/paper_grasping/scene.py": "2704b528f581519dec09eef5af583988bca189ff9ceb81cec00426d8027d722c",
    "source/tacex_tasks/tacex_tasks/paper_grasping/state.py": "4ad17308705ab48a34041c18457fbdce2be78a883cde73e40a5a9a246844991d",
    "source/tacex_tasks/tacex_tasks/paper_grasping/trajectory.py": "aa214f7cc802beb151dcec1207bfb3c2d4c6fe7e947421ca839a1b1f68984257",
    "source/tacex_tasks/tacex_tasks/paper_grasping/trajectory_analysis.py": "ebeb3dbce66e1c62e2a9cb6cfc9e1f199260dd7a0c60f9e56c6d9004bd44c272",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_p.yaml": "64f677b0a0b90e5b825f5a76e5803442fe711ec8428a7ea8d51da34409d214d6",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_tp.yaml": "751a97b394a069b0d9ed7c3eb5848a6d02b0df266bb3a6511b7b7a3455c4a5b6",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vp.yaml": "0e137d61a5a5302d78cc7e1cbf91d5c451821cf993bfe437702e239190099781",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vtp.yaml": "b59e84705e23258aac6a7e9e1ebb64614c6f302e9e9c24326f8adf41172b2852",
    "scripts/paper_grasping/_bootstrap.py": "a468a2271762af30716f0f4c72bc86ce80ce4948ff1d7774452f3401346dd08d",
    "scripts/paper_grasping/analyze_trajectories.py": "984c8236a2a039b049bee26994e0c44e5d303426ea3f3d1489ceede4ee21a73a",
    "scripts/paper_grasping/evaluate_800.py": "6a70f18883626c86f4e271d543e676a68841f3668d65003cf28f7cd1fd2fc427",
    "scripts/paper_grasping/evaluate_grid.py": "7494638ee99507ce39e169a3ff8bc6b55d1ac9e96fecbb955a1c463c030b2451",
    "scripts/paper_grasping/prepare_occlusion.py": "3308fb19b368c3676200875fe49debf7d95a30768dd4fb2bc6c6c781ecde2dc4",
    "scripts/paper_grasping/smoke.py": "23ae2cb2425e536f90f03a0a17aaef856bd1a96bf61477b7502bb9d744253507",
    "scripts/paper_grasping/train.py": "85b693e00365649a418c7d400835df192ea661bdc056d557aad9850a11b6f02b",
    "scripts/paper_grasping/train_occlusion_predictor.py": "3ae240696fe44c5ea158a1dd78699e8b86cdbdcd4bd713560cf575a6d1f6f368"
}


BEFORE_BUDGET200 = {**AFTER_WIDE150, SELF_PATH: "0e1877ab39b55c8a67944b66eb181ddfddb94de79642e5cc2a2b172480712f97"}
AFTER_BUDGET200 = {**AFTER_WIDE150, **{
    "scripts/paper_grasping/train.py": "68a49d4dfd659921a53ffdcdb7de4a88877a880671ad617bbcb3f2b10fd3e5a0",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_p.yaml": "ec58d441ef5832fc63ac2e99bf5d16ffd2bd2082cfc2ac5977d1bdba912e947e",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vp.yaml": "9156ebfcc677620ef9f8651e58a488f00362fe0304a1f90f1a5ca4468f42f72c",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_tp.yaml": "0787ce520844d9e80aa9d1ac75e32902e9b66d0ad76cf031447c3035c14916eb",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vtp.yaml": "58f36b21b11baaa0f0321a1110ef69e8037fd7572075b1c7352ddded7e0328a7"
}}


BEFORE_GELFUSION = {**AFTER_BUDGET200, SELF_PATH: "6f3a99a3d9e3c35021a47ff997f58a92939c545f58b165f61c6b8fdf138f974c"}
AFTER_GELFUSION = {
    "source/tacex_tasks/tacex_tasks/paper_grasping/__init__.py": "8e97818a6c8d11a92afc6907f75b724cd2e4c8fcff56eabed24018abfd40b8c0",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/__init__.py": "136bbb4cdfaf2127b7501bb6d918dd4bb347bf1be40ba05de3470458d92c7861",
    "source/tacex_tasks/tacex_tasks/paper_grasping/artifacts.py": "f5d30d846d9b3c7e5fe169bec22ff0ad277dd9d4fd8d542849e25c07608d5251",
    "source/tacex_tasks/tacex_tasks/paper_grasping/bbox.py": "70dc4236ddc5b77411fb0a7360f4714e01489f34061b6c92e8273bbd16b16075",
    "source/tacex_tasks/tacex_tasks/paper_grasping/control.py": "2e6cd68e0733308cee569919dcff517ebff272aa950f2db2e9207b9354a5db3e",
    "source/tacex_tasks/tacex_tasks/paper_grasping/encoders.py": "6eb27b605daf36d6ac9a9ce1c352b30060c337919a78c84cf09d5dd318a02f4e",
    "source/tacex_tasks/tacex_tasks/paper_grasping/env.py": "341fd2ffbe3f0d633dc6f87ce720e2e30cf03601a37cc3b44bcb5c2dfae28d94",
    "source/tacex_tasks/tacex_tasks/paper_grasping/evaluation.py": "788b386b9b6d2671408dd6f43ad477ac344c52e051d75fffc93c6aca02dae529",
    "source/tacex_tasks/tacex_tasks/paper_grasping/fusion.py": "a12a59ee1961e6df54f80ea2e719ea8c453ba8488b24926810c38f37de4d5f52",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/__init__.py": "5edaaf956c56287085fe409f3c1c2bbb84e82d54266d0f5aed977d8fd4051468",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/__init__.py": "28eeb51b80eef72815477f7c736ac465d38546fa3ccca539e1083837a46ad0c3",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/actor.py": "1cc6df31747cdbaa4b5f5ca0f8dfec8b049b407a94769df16a505efdf514d5c2",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/agents/__init__.py": "bfa9bed2755a01727974aea4b98abeb7600ccee81e242f3e0e9f58084cf02582",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/config.py": "b16b46b29182abea5050a4839d7b4849ec0cfaaca5f8cd5de9ee482eebe4ffc7",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/observations.py": "416af64329f86efc2d4837afe2275f0f071229ce3a3e6899e3ae0b0d3a07eefa",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/registration.py": "b095ee8539414d275e75cd09624b9be0f6210a78c4b623f76bdfb156e90b8a48",
    "source/tacex_tasks/tacex_tasks/paper_grasping/models.py": "415bdbe621baed2c0185586883a7c5fc48395a1264a7daf5b34b788d82f25f86",
    "source/tacex_tasks/tacex_tasks/paper_grasping/occlusion.py": "56c686700785736f06744a892c8594bb4fae6e1dd02880c04e2afae4ec681981",
    "source/tacex_tasks/tacex_tasks/paper_grasping/ppo.py": "3d035285f86d5ca93eb23d9574ab654548aa970fe4c443eea84b13c7842bacf9",
    "source/tacex_tasks/tacex_tasks/paper_grasping/protocol.py": "40c6e2330af952c479e1ad0d10b552017d2ec3c44fd34bb6400a55196d521ff0",
    "source/tacex_tasks/tacex_tasks/paper_grasping/runtime.py": "858cfb4149402822269d40f77a2b4c710e70b866843580621fa0e1185e4d6174",
    "source/tacex_tasks/tacex_tasks/paper_grasping/scene.py": "8bf6e03441c9fa21999c9f8f0244926aab1681807ad92ce6625424bd61a4d5af",
    "source/tacex_tasks/tacex_tasks/paper_grasping/state.py": "4ad17308705ab48a34041c18457fbdce2be78a883cde73e40a5a9a246844991d",
    "source/tacex_tasks/tacex_tasks/paper_grasping/trajectory.py": "aa214f7cc802beb151dcec1207bfb3c2d4c6fe7e947421ca839a1b1f68984257",
    "source/tacex_tasks/tacex_tasks/paper_grasping/trajectory_analysis.py": "ebeb3dbce66e1c62e2a9cb6cfc9e1f199260dd7a0c60f9e56c6d9004bd44c272",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_p.yaml": "ec58d441ef5832fc63ac2e99bf5d16ffd2bd2082cfc2ac5977d1bdba912e947e",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_tp.yaml": "0787ce520844d9e80aa9d1ac75e32902e9b66d0ad76cf031447c3035c14916eb",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vp.yaml": "9156ebfcc677620ef9f8651e58a488f00362fe0304a1f90f1a5ca4468f42f72c",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vtp.yaml": "58f36b21b11baaa0f0321a1110ef69e8037fd7572075b1c7352ddded7e0328a7",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/agents/ppo.yaml": "9fc41a19abdefe93a035f505c8b29526b7b9cdcbc3354b42143e610d5938560d",
    "scripts/paper_grasping/_bootstrap.py": "a468a2271762af30716f0f4c72bc86ce80ce4948ff1d7774452f3401346dd08d",
    "scripts/paper_grasping/analyze_trajectories.py": "984c8236a2a039b049bee26994e0c44e5d303426ea3f3d1489ceede4ee21a73a",
    "scripts/paper_grasping/evaluate_800.py": "6a70f18883626c86f4e271d543e676a68841f3668d65003cf28f7cd1fd2fc427",
    "scripts/paper_grasping/evaluate_grid.py": "7494638ee99507ce39e169a3ff8bc6b55d1ac9e96fecbb955a1c463c030b2451",
    "scripts/paper_grasping/prepare_occlusion.py": "3308fb19b368c3676200875fe49debf7d95a30768dd4fb2bc6c6c781ecde2dc4",
    "scripts/paper_grasping/smoke.py": "d09c555e4d899483483b18c8d2f5610ad51ac87b4ad5306de5da82c35f823d6c",
    "scripts/paper_grasping/train.py": "d5399b5c194b406f81bf64a18a1c1000044e96563860cea7fccef9a8e6958cdf",
    "scripts/paper_grasping/train_occlusion_predictor.py": "3ae240696fe44c5ea158a1dd78699e8b86cdbdcd4bd713560cf575a6d1f6f368"
}


def equivalent_p_optimization(previous, current):
    # The migration registry itself is trusted executing code. New manifests
    # include its digest; successor digests below cover every other source file.
    without_self = {key: value for key, value in current.items() if key != SELF_PATH}
    if (without_self == AFTER_GLOBAL_TOUCH
            and set(current) == set(AFTER_GLOBAL_TOUCH) | {SELF_PATH}):
        return previous == BEFORE_GLOBAL_TOUCH or equivalent_p_optimization(previous, BEFORE_GLOBAL_TOUCH)
    if (without_self == AFTER_SPATIAL_TOUCH
            and set(current) == set(AFTER_SPATIAL_TOUCH) | {SELF_PATH}):
        return previous == BEFORE_SPATIAL_TOUCH or equivalent_p_optimization(previous, BEFORE_SPATIAL_TOUCH)
    if (without_self == AFTER_PRETRAINED_SMOKE_ENTRY
            and set(current) == set(AFTER_PRETRAINED_SMOKE_ENTRY) | {SELF_PATH}):
        return (previous == BEFORE_PRETRAINED_SMOKE_ENTRY
                or equivalent_p_optimization(previous, BEFORE_PRETRAINED_SMOKE_ENTRY))
    if (without_self == AFTER_PRETRAINING_ANNOTATION_BATCHING
            and set(current) == set(AFTER_PRETRAINING_ANNOTATION_BATCHING) | {SELF_PATH}):
        # Only auxiliary-label allocation/cleanup changes; saved static RGB,
        # label semantics and every existing policy execution remain unchanged.
        return (previous == BEFORE_PRETRAINING_ANNOTATION_BATCHING
                or equivalent_p_optimization(previous, BEFORE_PRETRAINING_ANNOTATION_BATCHING))
    if (without_self == AFTER_VISUAL_PRETRAINING
            and set(current) == set(AFTER_VISUAL_PRETRAINING) | {SELF_PATH}):
        # New offline assets/tasks opt in. Legacy encoders emit the original
        # schema and every existing method retains its original update path.
        return (previous == BEFORE_VISUAL_PRETRAINING
                or equivalent_p_optimization(previous, BEFORE_VISUAL_PRETRAINING))
    if (without_self == AFTER_VISUAL_SUPERVISED
            and set(current) == set(AFTER_VISUAL_SUPERVISED) | {SELF_PATH}):
        # Only new task variants use cached PPO and a separate XY optimizer.
        # Existing methods/configurations retain their previous update paths.
        return (previous == BEFORE_VISUAL_SUPERVISED
                or equivalent_p_optimization(previous, BEFORE_VISUAL_SUPERVISED))
    if (without_self == AFTER_VISUAL_MEMORY_THROUGHPUT
            and set(current) == set(AFTER_VISUAL_MEMORY_THROUGHPUT) | {SELF_PATH}):
        # Legacy YAMLs retain their original checkpointed update. Only explicit
        # throughput configurations use sample-weighted gradient accumulation.
        return (previous == BEFORE_VISUAL_MEMORY_THROUGHPUT
                or equivalent_p_optimization(previous, BEFORE_VISUAL_MEMORY_THROUGHPUT))
    if (without_self == AFTER_VISUAL_POSITION_AUX
            and set(current) == set(AFTER_VISUAL_POSITION_AUX) | {SELF_PATH}):
        # New pixel observations and optimizers are selected only by the two
        # independent methods. Existing task branches, actions and rewards stay
        # identical; task/checkpoint checks still reject cross-method loading.
        return (previous == BEFORE_VISUAL_POSITION_AUX
                or equivalent_p_optimization(previous, BEFORE_VISUAL_POSITION_AUX))
    if (without_self == AFTER_VTP_VISION_CONCAT
            and set(current) == set(AFTER_VTP_VISION_CONCAT) | {SELF_PATH}):
        # Only the new method appends vision to the original VTP mixture.
        # Older task/model/physics contracts and exact source checks remain intact.
        return (previous == BEFORE_VTP_VISION_CONCAT
                or equivalent_p_optimization(previous, BEFORE_VTP_VISION_CONCAT))
    if (without_self == AFTER_VTP_VISUAL_WEIGHTED_CONCAT
            and set(current) == set(AFTER_VTP_VISUAL_WEIGHTED_CONCAT) | {SELF_PATH}):
        # A task-isolated visual branch replaces T only for the new method.
        # Preserve old source decisions without accepting unrelated edits.
        return (previous == BEFORE_VTP_VISUAL_WEIGHTED_CONCAT
                or equivalent_p_optimization(previous, BEFORE_VTP_VISUAL_WEIGHTED_CONCAT))
    if (without_self == AFTER_MULTI_OBJECT_REGISTRATION
            and set(current) == set(AFTER_MULTI_OBJECT_REGISTRATION) | {SELF_PATH}):
        # Only task enumeration and per-object configuration names change.
        # Existing IDs/classes, actors, YAMLs, physics and tensor contracts stay
        # identical. Also retain artifacts created before the audited NoGRU fix
        # changed only this registry's digest.
        return (previous == BEFORE_MULTI_OBJECT_REGISTRATION
                or previous == BEFORE_NOGRU_SOURCE_FIX
                or equivalent_p_optimization(previous, BEFORE_MULTI_OBJECT_REGISTRATION))
    if (without_self == AFTER_VTP_WEIGHTED_CONCAT
            and set(current) == set(AFTER_VTP_WEIGHTED_CONCAT) | {SELF_PATH}):
        # A separate task changes only its own actor fusion and input width.
        # Retain exact source matching and existing task/method isolation.
        return (previous == BEFORE_VTP_WEIGHTED_CONCAT
                or equivalent_p_optimization(previous, BEFORE_VTP_WEIGHTED_CONCAT))
    if (without_self == AFTER_EVALUATION_PERFORMANCE
            and set(current) == set(AFTER_EVALUATION_PERFORMANCE) | {SELF_PATH}):
        # Evaluation-only invariant caches and terminal snapshots; preserve all
        # task/reward/scene and artifact checks, with an exact predecessor chain.
        return (previous == BEFORE_EVALUATION_PERFORMANCE
                or previous == DURING_EVALUATION_PERFORMANCE
                or equivalent_p_optimization(previous, BEFORE_EVALUATION_PERFORMANCE))
    if (without_self == AFTER_VTP_ABLATIONS
            and set(current) == set(AFTER_VTP_ABLATIONS) | {SELF_PATH}):
        # Two task-isolated original-VTP ablations opt into baseline observation
        # collection; all pre-existing methods retain their previous branches.
        return previous == BEFORE_VTP_ABLATIONS or equivalent_p_optimization(previous, BEFORE_VTP_ABLATIONS)
    if (without_self == AFTER_PRIVILEGED_STATE
            and set(current) == set(AFTER_PRIVILEGED_STATE) | {SELF_PATH}):
        # One explicit state-only task skips image encoding; all existing
        # methods keep their prior branch and exact predecessor identity.
        return previous == BEFORE_PRIVILEGED_STATE or equivalent_p_optimization(previous, BEFORE_PRIVILEGED_STATE)
    if (without_self == AFTER_RANDOM_PLAY
            and set(current) == set(AFTER_RANDOM_PLAY) | {SELF_PATH}):
        # A separate visual-inspection entrypoint leaves every existing runtime
        # and grid evaluator unchanged; predecessor matching remains exact.
        return previous == BEFORE_RANDOM_PLAY or equivalent_p_optimization(previous, BEFORE_RANDOM_PLAY)
    if (without_self == AFTER_GROUPED_TACTILE_GATE
            and set(current) == set(AFTER_GROUPED_TACTILE_GATE) | {SELF_PATH}):
        # Task-isolated grouped attention leaves all existing runtime paths intact.
        return previous == BEFORE_GROUPED_TACTILE_GATE or equivalent_p_optimization(previous, BEFORE_GROUPED_TACTILE_GATE)
    if (without_self == AFTER_PER_SENSOR_3FRAME
            and set(current) == set(AFTER_PER_SENSOR_3FRAME) | {SELF_PATH}):
        # Independent sensor projections affect only the new task and actor.
        return previous == BEFORE_PER_SENSOR_3FRAME or equivalent_p_optimization(previous, BEFORE_PER_SENSOR_3FRAME)
    if (without_self == AFTER_RETAC and set(current) == set(AFTER_RETAC) | {SELF_PATH}):
        # New task-isolated fusion leaves existing policy/scene/training paths intact.
        return previous == BEFORE_RETAC or equivalent_p_optimization(previous, BEFORE_RETAC)
    if (without_self == AFTER_VISUOTACTILE_NO_GATE
            and set(current) == set(AFTER_VISUOTACTILE_NO_GATE) | {SELF_PATH}):
        # Existing tasks keep measured gating. The ablation has its own task identity.
        return (previous == BEFORE_VISUOTACTILE_NO_GATE
                or equivalent_p_optimization(previous, BEFORE_VISUOTACTILE_NO_GATE))
    if (without_self == AFTER_VTT_QKNORM_DIM256
            and set(current) == set(AFTER_VTT_QKNORM_DIM256) | {SELF_PATH}):
        # The new width is selected only by its own task and agent config.
        return (previous == BEFORE_VTT_QKNORM_DIM256
                or equivalent_p_optimization(previous, BEFORE_VTT_QKNORM_DIM256))
    if (without_self == AFTER_VTT_QKNORM
            and set(current) == set(AFTER_VTT_QKNORM) | {SELF_PATH}):
        # The original VTT retains its dot-product SDPA and registration. Only
        # the independently registered variant selects the normalized score.
        return (previous == BEFORE_VTT_QKNORM
                or equivalent_p_optimization(previous, BEFORE_VTT_QKNORM))
    if (without_self == AFTER_GELFUSION_QKNORM
            and set(current) == set(AFTER_GELFUSION_QKNORM) | {SELF_PATH}):
        # Separate cosine-attention tasks plus opt-in logging preserve existing
        # policy computation. Task/method checks still reject cross-method use.
        return (previous == BEFORE_GELFUSION_QKNORM
                or equivalent_p_optimization(previous, BEFORE_GELFUSION_QKNORM))
    if (without_self == AFTER_RELIABILITY
            and set(current) == set(AFTER_RELIABILITY) | {SELF_PATH}):
        # New task-isolated gates and their optional observer schema preserve
        # all existing policies, physical protocols and supervision artifacts.
        return (previous == BEFORE_RELIABILITY
                or equivalent_p_optimization(previous, BEFORE_RELIABILITY))
    if (without_self == AFTER_VT_LEGACY
            and set(current) == set(AFTER_VT_LEGACY) | {SELF_PATH}):
        # Additional Actor/config/tasks do not change existing methods. Keep
        # exact source predecessors and task/method isolation authoritative.
        return (previous == BEFORE_VT_LEGACY
                or equivalent_p_optimization(previous, BEFORE_VT_LEGACY))
    if (without_self == AFTER_ALPHA_RECORDING
            and set(current) == set(AFTER_ALPHA_RECORDING) | {SELF_PATH}):
        # Only an optional evaluation observer is added. Preserve the exact old
        # migration chain without accepting arbitrary source/parameter drift.
        return (previous == BEFORE_ALPHA_RECORDING
                or equivalent_p_optimization(previous, BEFORE_ALPHA_RECORDING))
    if (without_self == AFTER_VTP_CONCAT and set(current) == set(AFTER_VTP_CONCAT) | {SELF_PATH}):
        # Registering a current-frame concatenation method leaves all existing
        # environment/model/update paths unchanged. Policies stay task-isolated.
        return previous in (BEFORE_VTP_CONCAT, BEFORE_VTT, BEFORE_VISUOTACTILE_RL,
                            BEFORE_GELFUSION, BEFORE_BUDGET200, BEFORE_WIDE150,
                            BEFORE_TRAJECTORY_DIAGNOSTICS, BEFORE_GUI_CONTRACT,
                            BEFORE_TERMINAL_REWARD, BEFORE_WINDOW_SUCCESS, BEFORE_REWARD_CONSOLE,
                            BEFORE_P_OPTIMIZATION, BEFORE_NO_CONTACT_PROTOCOL)
    if (without_self == AFTER_VTT and set(current) == set(AFTER_VTT) | {SELF_PATH}):
        # Optional spatial encoding/raw auxiliary inputs/metric logging preserve
        # existing model computations. Task/method checks still isolate policies.
        return previous in (BEFORE_VTT, BEFORE_VISUOTACTILE_RL, BEFORE_GELFUSION, BEFORE_BUDGET200,
                            BEFORE_WIDE150, BEFORE_TRAJECTORY_DIAGNOSTICS, BEFORE_GUI_CONTRACT,
                            BEFORE_TERMINAL_REWARD, BEFORE_WINDOW_SUCCESS, BEFORE_REWARD_CONSOLE,
                            BEFORE_P_OPTIMIZATION, BEFORE_NO_CONTACT_PROTOCOL)
    if (without_self == AFTER_VISUOTACTILE_RL
            and set(current) == set(AFTER_VISUOTACTILE_RL) | {SELF_PATH}):
        # An optional depth-input hook and one raw scaler key do not change the
        # inputs or learned computation of existing baseline/GelFusion tasks.
        return previous in (BEFORE_VISUOTACTILE_RL, BEFORE_GELFUSION, BEFORE_BUDGET200,
                            BEFORE_WIDE150, BEFORE_TRAJECTORY_DIAGNOSTICS, BEFORE_GUI_CONTRACT,
                            BEFORE_TERMINAL_REWARD, BEFORE_WINDOW_SUCCESS, BEFORE_REWARD_CONSOLE,
                            BEFORE_P_OPTIMIZATION, BEFORE_NO_CONTACT_PROTOCOL)
    if (without_self == AFTER_GELFUSION
            and set(current) == set(AFTER_GELFUSION) | {SELF_PATH}):
        # New method hooks leave default-policy inputs/physics/PPO unchanged.
        # Method/task checks still prevent loading a baseline as GelFusion.
        return previous in (BEFORE_GELFUSION, BEFORE_BUDGET200, BEFORE_WIDE150,
                            BEFORE_TRAJECTORY_DIAGNOSTICS, BEFORE_GUI_CONTRACT,
                            BEFORE_TERMINAL_REWARD, BEFORE_WINDOW_SUCCESS, BEFORE_REWARD_CONSOLE,
                            BEFORE_P_OPTIMIZATION, BEFORE_NO_CONTACT_PROTOCOL)
    if (without_self == AFTER_BUDGET200
            and set(current) == set(AFTER_BUDGET200) | {SELF_PATH}):
        # Only the CLI/YAML default total budget changes; explicit/saved budgets
        # and the task/reward/source-drift checks remain authoritative.
        return previous in (BEFORE_BUDGET200, BEFORE_WIDE150, BEFORE_TRAJECTORY_DIAGNOSTICS,
                            BEFORE_GUI_CONTRACT, BEFORE_TERMINAL_REWARD, BEFORE_WINDOW_SUCCESS,
                            BEFORE_REWARD_CONSOLE, BEFORE_P_OPTIMIZATION, BEFORE_NO_CONTACT_PROTOCOL)
    if (without_self == AFTER_WIDE150
            and set(current) == set(AFTER_WIDE150) | {SELF_PATH}):
        # Source compatibility only: task/version and new scene identity still
        # reject cross-protocol checkpoints and geometric supervision artifacts.
        return previous in (BEFORE_WIDE150, BEFORE_TRAJECTORY_DIAGNOSTICS,
                            BEFORE_GUI_CONTRACT, BEFORE_TERMINAL_REWARD, BEFORE_WINDOW_SUCCESS,
                            BEFORE_REWARD_CONSOLE, BEFORE_P_OPTIMIZATION, BEFORE_NO_CONTACT_PROTOCOL)
    if (without_self == AFTER_TRAJECTORY_DIAGNOSTICS
            and set(current) == set(AFTER_TRAJECTORY_DIAGNOSTICS) | {SELF_PATH}):
        return previous in (BEFORE_TRAJECTORY_DIAGNOSTICS, BEFORE_GUI_CONTRACT, BEFORE_TERMINAL_REWARD,
                            BEFORE_WINDOW_SUCCESS, BEFORE_REWARD_CONSOLE,
                            BEFORE_P_OPTIMIZATION, BEFORE_NO_CONTACT_PROTOCOL)
    if (without_self == AFTER_GUI_CONTRACT
            and set(current) == set(AFTER_GUI_CONTRACT) | {SELF_PATH}):
        return previous in (BEFORE_GUI_CONTRACT, BEFORE_TERMINAL_REWARD, BEFORE_WINDOW_SUCCESS,
                            BEFORE_REWARD_CONSOLE, BEFORE_P_OPTIMIZATION, BEFORE_NO_CONTACT_PROTOCOL)
    if (without_self == AFTER_TERMINAL_REWARD
            and set(current) == set(AFTER_TERMINAL_REWARD) | {SELF_PATH}):
        return previous in (BEFORE_TERMINAL_REWARD, BEFORE_WINDOW_SUCCESS, BEFORE_REWARD_CONSOLE,
                            BEFORE_P_OPTIMIZATION, BEFORE_NO_CONTACT_PROTOCOL)
    if (without_self == AFTER_WINDOW_SUCCESS
            and set(current) == set(AFTER_WINDOW_SUCCESS) | {SELF_PATH}):
        return previous in (BEFORE_WINDOW_SUCCESS, BEFORE_REWARD_CONSOLE,
                            BEFORE_P_OPTIMIZATION, BEFORE_NO_CONTACT_PROTOCOL)
    if (without_self == AFTER_REWARD_CONSOLE
            and set(current) == set(AFTER_REWARD_CONSOLE) | {SELF_PATH}):
        return previous in (BEFORE_REWARD_CONSOLE, BEFORE_P_OPTIMIZATION, BEFORE_NO_CONTACT_PROTOCOL)
    if (without_self == AFTER_NO_CONTACT_PROTOCOL
            and set(current) == set(AFTER_NO_CONTACT_PROTOCOL) | {SELF_PATH}):
        # Only provenance compatibility. load_run separately checks task/reward
        # versions, so a v0 optical-reward checkpoint cannot resume a v1 task.
        return previous in (BEFORE_P_OPTIMIZATION, BEFORE_NO_CONTACT_PROTOCOL)
    return (
        previous == BEFORE_P_OPTIMIZATION
        and set(current) == set(AFTER_P_OPTIMIZATION) | {SELF_PATH}
        and {key: value for key, value in current.items() if key != SELF_PATH} == AFTER_P_OPTIMIZATION
    )

BEFORE_NO_CONTACT_PROTOCOL = {
    "source/tacex_tasks/tacex_tasks/paper_grasping/__init__.py": "7820895bc0f0fff7c896ba243ba775a74dc0b3e6cb971f18330ee9e64fc83d01",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/__init__.py": "136bbb4cdfaf2127b7501bb6d918dd4bb347bf1be40ba05de3470458d92c7861",
    "source/tacex_tasks/tacex_tasks/paper_grasping/artifacts.py": "e86facb50b9e625a95d97cc6791f88475e5a46ddd116d4b5e22f5f0d913a8f51",
    "source/tacex_tasks/tacex_tasks/paper_grasping/bbox.py": "70dc4236ddc5b77411fb0a7360f4714e01489f34061b6c92e8273bbd16b16075",
    "source/tacex_tasks/tacex_tasks/paper_grasping/compatibility.py": "c626371397353608631be115746ba4bc6509f2473781b009ccb2b2084bda69b4",
    "source/tacex_tasks/tacex_tasks/paper_grasping/control.py": "2e6cd68e0733308cee569919dcff517ebff272aa950f2db2e9207b9354a5db3e",
    "source/tacex_tasks/tacex_tasks/paper_grasping/encoders.py": "2ef43f386717f027908a02f50186ef8b320c811c43ab5f7d15da6433c7e585e3",
    "source/tacex_tasks/tacex_tasks/paper_grasping/env.py": "d506de9a427558c0077222c1dcbe20bb00790475a9fe99f0408a8aa6d2eab12f",
    "source/tacex_tasks/tacex_tasks/paper_grasping/evaluation.py": "16d9cc3d0cb97918befee5969231c8aeee670ffaf8c4cc0183d7fb955ee30ab3",
    "source/tacex_tasks/tacex_tasks/paper_grasping/fusion.py": "a12a59ee1961e6df54f80ea2e719ea8c453ba8488b24926810c38f37de4d5f52",
    "source/tacex_tasks/tacex_tasks/paper_grasping/models.py": "0c0b31caba0f0395481f77a0416f04a517740bbdb78e742925a3c1ac031a4bec",
    "source/tacex_tasks/tacex_tasks/paper_grasping/occlusion.py": "964108c039653e57587d0bbbf4fac8fe556d84928510db3fb802ab81fa986af9",
    "source/tacex_tasks/tacex_tasks/paper_grasping/ppo.py": "0582ee56a9c54dc387f557e6aad8d6c6bd7061fbb624d22def2d01aafc13368e",
    "source/tacex_tasks/tacex_tasks/paper_grasping/protocol.py": "01e19c73d19fa2ce8d17e0e36505e3c6479d009d5444684ebd975fae4e94dda5",
    "source/tacex_tasks/tacex_tasks/paper_grasping/runtime.py": "475595dc7d18daf75be6be0da2089026e3ebe810cadfb9dfa2b8aa6a6e7e05f6",
    "source/tacex_tasks/tacex_tasks/paper_grasping/scene.py": "e64f144f2bc033100d234601f9663ae674a4f9841fa6fb9b4400009f37ca7919",
    "source/tacex_tasks/tacex_tasks/paper_grasping/state.py": "c4c4e8a7a4b70af549f9a34e19facbdfd79370253502101e4ad9eed2b9264be5",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_p.yaml": "64f677b0a0b90e5b825f5a76e5803442fe711ec8428a7ea8d51da34409d214d6",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_tp.yaml": "751a97b394a069b0d9ed7c3eb5848a6d02b0df266bb3a6511b7b7a3455c4a5b6",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vp.yaml": "0e137d61a5a5302d78cc7e1cbf91d5c451821cf993bfe437702e239190099781",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vtp.yaml": "b59e84705e23258aac6a7e9e1ebb64614c6f302e9e9c24326f8adf41172b2852",
    "scripts/paper_grasping/_bootstrap.py": "906b809d0a3eb80d5f66bc74a98eb51f359b2a47bc368c475495b0d7d37da6e8",
    "scripts/paper_grasping/evaluate_800.py": "ca5285ea532156ab0a0999f17ed8be28a8c2cb30a17162a3c760d6bdca5e1db8",
    "scripts/paper_grasping/prepare_occlusion.py": "c0001fad7d28af23115734a888640d5a8f72f8706e99b3f2da443aea66001f08",
    "scripts/paper_grasping/smoke.py": "232802ba1e6d667b2dd2144e31dd22b2393eecc67de155ac40fb79d41b992a31",
    "scripts/paper_grasping/train.py": "21e005d68bfff6c557fa19a089fe581c8a06d43dd7321942d22d2092698ac5fa",
    "scripts/paper_grasping/train_occlusion_predictor.py": "e27c78d0a2b6168b2668e9cae46219efa13b078f610a71ebd30a7d48ea173748"
}

AFTER_NO_CONTACT_PROTOCOL = {'scripts/paper_grasping/_bootstrap.py': '150e19a27a93f60a82ac7f4480ab09a3ae15464f7bb8daf34de9b64a894443ac',
 'scripts/paper_grasping/evaluate_800.py': 'ea5868e46a1dde583fa93632692b8b20de79498bf7ded74726ea381a72d6330c',
 'scripts/paper_grasping/prepare_occlusion.py': '3a0465d4f6617cd672eaa705db34d3491f4478a8d64f32ede6714207819bcdf9',
 'scripts/paper_grasping/smoke.py': '921ec7142784aaef9a6947f2ab8af7377b38547e95d0df94c93974e870b7381c',
 'scripts/paper_grasping/train.py': '8d19418232389168a10159debc4eabf44463b5c8f006adfe3eedb2e153aad15a',
 'scripts/paper_grasping/train_occlusion_predictor.py': '3ae240696fe44c5ea158a1dd78699e8b86cdbdcd4bd713560cf575a6d1f6f368',
 'source/tacex_tasks/tacex_tasks/paper_grasping/__init__.py': 'dc90026e8c576959ab41b65f8c29445eb8d2ec214defa965f956b55fb8220adc',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/__init__.py': '136bbb4cdfaf2127b7501bb6d918dd4bb347bf1be40ba05de3470458d92c7861',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_p.yaml': '64f677b0a0b90e5b825f5a76e5803442fe711ec8428a7ea8d51da34409d214d6',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_tp.yaml': '751a97b394a069b0d9ed7c3eb5848a6d02b0df266bb3a6511b7b7a3455c4a5b6',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vp.yaml': '0e137d61a5a5302d78cc7e1cbf91d5c451821cf993bfe437702e239190099781',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vtp.yaml': 'b59e84705e23258aac6a7e9e1ebb64614c6f302e9e9c24326f8adf41172b2852',
 'source/tacex_tasks/tacex_tasks/paper_grasping/artifacts.py': 'eea6d66e8d2392303d4e8e7bbc280f88e3121b6c74c64efaa6e006c0bac86828',
 'source/tacex_tasks/tacex_tasks/paper_grasping/bbox.py': '70dc4236ddc5b77411fb0a7360f4714e01489f34061b6c92e8273bbd16b16075',
 'source/tacex_tasks/tacex_tasks/paper_grasping/control.py': '2e6cd68e0733308cee569919dcff517ebff272aa950f2db2e9207b9354a5db3e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/encoders.py': '6eb27b605daf36d6ac9a9ce1c352b30060c337919a78c84cf09d5dd318a02f4e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/env.py': '2aac37adbf8750280f68c06ec3683b3fb016a1227a069be44f7e9d2ef7d27582',
 'source/tacex_tasks/tacex_tasks/paper_grasping/evaluation.py': '16d9cc3d0cb97918befee5969231c8aeee670ffaf8c4cc0183d7fb955ee30ab3',
 'source/tacex_tasks/tacex_tasks/paper_grasping/fusion.py': 'a12a59ee1961e6df54f80ea2e719ea8c453ba8488b24926810c38f37de4d5f52',
 'source/tacex_tasks/tacex_tasks/paper_grasping/models.py': '291da5fea7d54d2b6739f168f2195569b6c12f546eafed1fa7453ba4500bf294',
 'source/tacex_tasks/tacex_tasks/paper_grasping/occlusion.py': '56c686700785736f06744a892c8594bb4fae6e1dd02880c04e2afae4ec681981',
 'source/tacex_tasks/tacex_tasks/paper_grasping/ppo.py': '0582ee56a9c54dc387f557e6aad8d6c6bd7061fbb624d22def2d01aafc13368e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/protocol.py': 'b14a73a26c8295e9939398aeff69a14dd22bf65652a5d47047f3aa669dbc8d62',
 'source/tacex_tasks/tacex_tasks/paper_grasping/runtime.py': '6f32edfa0fe576789d6fb7e60470c63c36a095f3e33aa12dd5740551912bc43d',
 'source/tacex_tasks/tacex_tasks/paper_grasping/scene.py': '867b696908f1e308931c3195435257d165d8d695d0dc86314f6386aef65f0dde',
 'source/tacex_tasks/tacex_tasks/paper_grasping/state.py': 'c4c4e8a7a4b70af549f9a34e19facbdfd79370253502101e4ad9eed2b9264be5'}



BEFORE_REWARD_CONSOLE = {'scripts/paper_grasping/_bootstrap.py': '150e19a27a93f60a82ac7f4480ab09a3ae15464f7bb8daf34de9b64a894443ac',
 'scripts/paper_grasping/evaluate_800.py': 'ea5868e46a1dde583fa93632692b8b20de79498bf7ded74726ea381a72d6330c',
 'scripts/paper_grasping/prepare_occlusion.py': '3a0465d4f6617cd672eaa705db34d3491f4478a8d64f32ede6714207819bcdf9',
 'scripts/paper_grasping/smoke.py': '921ec7142784aaef9a6947f2ab8af7377b38547e95d0df94c93974e870b7381c',
 'scripts/paper_grasping/train.py': '8d19418232389168a10159debc4eabf44463b5c8f006adfe3eedb2e153aad15a',
 'scripts/paper_grasping/train_occlusion_predictor.py': '3ae240696fe44c5ea158a1dd78699e8b86cdbdcd4bd713560cf575a6d1f6f368',
 'source/tacex_tasks/tacex_tasks/paper_grasping/__init__.py': 'dc90026e8c576959ab41b65f8c29445eb8d2ec214defa965f956b55fb8220adc',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/__init__.py': '136bbb4cdfaf2127b7501bb6d918dd4bb347bf1be40ba05de3470458d92c7861',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_p.yaml': '64f677b0a0b90e5b825f5a76e5803442fe711ec8428a7ea8d51da34409d214d6',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_tp.yaml': '751a97b394a069b0d9ed7c3eb5848a6d02b0df266bb3a6511b7b7a3455c4a5b6',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vp.yaml': '0e137d61a5a5302d78cc7e1cbf91d5c451821cf993bfe437702e239190099781',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vtp.yaml': 'b59e84705e23258aac6a7e9e1ebb64614c6f302e9e9c24326f8adf41172b2852',
 'source/tacex_tasks/tacex_tasks/paper_grasping/artifacts.py': 'eea6d66e8d2392303d4e8e7bbc280f88e3121b6c74c64efaa6e006c0bac86828',
 'source/tacex_tasks/tacex_tasks/paper_grasping/bbox.py': '70dc4236ddc5b77411fb0a7360f4714e01489f34061b6c92e8273bbd16b16075',
 'source/tacex_tasks/tacex_tasks/paper_grasping/compatibility.py': '0935535556bb7f6ddd640dba73d1473dac6a488e0a9c2f711335c7ef24bf300d',
 'source/tacex_tasks/tacex_tasks/paper_grasping/control.py': '2e6cd68e0733308cee569919dcff517ebff272aa950f2db2e9207b9354a5db3e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/encoders.py': '6eb27b605daf36d6ac9a9ce1c352b30060c337919a78c84cf09d5dd318a02f4e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/env.py': '2aac37adbf8750280f68c06ec3683b3fb016a1227a069be44f7e9d2ef7d27582',
 'source/tacex_tasks/tacex_tasks/paper_grasping/evaluation.py': '16d9cc3d0cb97918befee5969231c8aeee670ffaf8c4cc0183d7fb955ee30ab3',
 'source/tacex_tasks/tacex_tasks/paper_grasping/fusion.py': 'a12a59ee1961e6df54f80ea2e719ea8c453ba8488b24926810c38f37de4d5f52',
 'source/tacex_tasks/tacex_tasks/paper_grasping/models.py': '291da5fea7d54d2b6739f168f2195569b6c12f546eafed1fa7453ba4500bf294',
 'source/tacex_tasks/tacex_tasks/paper_grasping/occlusion.py': '56c686700785736f06744a892c8594bb4fae6e1dd02880c04e2afae4ec681981',
 'source/tacex_tasks/tacex_tasks/paper_grasping/ppo.py': '0582ee56a9c54dc387f557e6aad8d6c6bd7061fbb624d22def2d01aafc13368e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/protocol.py': 'b14a73a26c8295e9939398aeff69a14dd22bf65652a5d47047f3aa669dbc8d62',
 'source/tacex_tasks/tacex_tasks/paper_grasping/runtime.py': '6f32edfa0fe576789d6fb7e60470c63c36a095f3e33aa12dd5740551912bc43d',
 'source/tacex_tasks/tacex_tasks/paper_grasping/scene.py': '867b696908f1e308931c3195435257d165d8d695d0dc86314f6386aef65f0dde',
 'source/tacex_tasks/tacex_tasks/paper_grasping/state.py': 'c4c4e8a7a4b70af549f9a34e19facbdfd79370253502101e4ad9eed2b9264be5'}

AFTER_REWARD_CONSOLE = {'scripts/paper_grasping/_bootstrap.py': '150e19a27a93f60a82ac7f4480ab09a3ae15464f7bb8daf34de9b64a894443ac',
 'scripts/paper_grasping/evaluate_800.py': 'ea5868e46a1dde583fa93632692b8b20de79498bf7ded74726ea381a72d6330c',
 'scripts/paper_grasping/prepare_occlusion.py': '3a0465d4f6617cd672eaa705db34d3491f4478a8d64f32ede6714207819bcdf9',
 'scripts/paper_grasping/smoke.py': '921ec7142784aaef9a6947f2ab8af7377b38547e95d0df94c93974e870b7381c',
 'scripts/paper_grasping/train.py': 'dc512f46c5f5064fe120dc9ea312a84129d2aa966919ead1f9f0dc142a2c6edb',
 'scripts/paper_grasping/train_occlusion_predictor.py': '3ae240696fe44c5ea158a1dd78699e8b86cdbdcd4bd713560cf575a6d1f6f368',
 'source/tacex_tasks/tacex_tasks/paper_grasping/__init__.py': 'dc90026e8c576959ab41b65f8c29445eb8d2ec214defa965f956b55fb8220adc',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/__init__.py': '136bbb4cdfaf2127b7501bb6d918dd4bb347bf1be40ba05de3470458d92c7861',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_p.yaml': '64f677b0a0b90e5b825f5a76e5803442fe711ec8428a7ea8d51da34409d214d6',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_tp.yaml': '751a97b394a069b0d9ed7c3eb5848a6d02b0df266bb3a6511b7b7a3455c4a5b6',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vp.yaml': '0e137d61a5a5302d78cc7e1cbf91d5c451821cf993bfe437702e239190099781',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vtp.yaml': 'b59e84705e23258aac6a7e9e1ebb64614c6f302e9e9c24326f8adf41172b2852',
 'source/tacex_tasks/tacex_tasks/paper_grasping/artifacts.py': 'eea6d66e8d2392303d4e8e7bbc280f88e3121b6c74c64efaa6e006c0bac86828',
 'source/tacex_tasks/tacex_tasks/paper_grasping/bbox.py': '70dc4236ddc5b77411fb0a7360f4714e01489f34061b6c92e8273bbd16b16075',
 'source/tacex_tasks/tacex_tasks/paper_grasping/control.py': '2e6cd68e0733308cee569919dcff517ebff272aa950f2db2e9207b9354a5db3e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/encoders.py': '6eb27b605daf36d6ac9a9ce1c352b30060c337919a78c84cf09d5dd318a02f4e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/env.py': '2aac37adbf8750280f68c06ec3683b3fb016a1227a069be44f7e9d2ef7d27582',
 'source/tacex_tasks/tacex_tasks/paper_grasping/evaluation.py': '16d9cc3d0cb97918befee5969231c8aeee670ffaf8c4cc0183d7fb955ee30ab3',
 'source/tacex_tasks/tacex_tasks/paper_grasping/fusion.py': 'a12a59ee1961e6df54f80ea2e719ea8c453ba8488b24926810c38f37de4d5f52',
 'source/tacex_tasks/tacex_tasks/paper_grasping/models.py': '291da5fea7d54d2b6739f168f2195569b6c12f546eafed1fa7453ba4500bf294',
 'source/tacex_tasks/tacex_tasks/paper_grasping/occlusion.py': '56c686700785736f06744a892c8594bb4fae6e1dd02880c04e2afae4ec681981',
 'source/tacex_tasks/tacex_tasks/paper_grasping/ppo.py': 'f3ee18feb8c34c66df81ff43608f1de2e685221507d9b4112ecc982d64ab625e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/protocol.py': 'b14a73a26c8295e9939398aeff69a14dd22bf65652a5d47047f3aa669dbc8d62',
 'source/tacex_tasks/tacex_tasks/paper_grasping/runtime.py': 'f44640cc0409941e91836f9f6eb890d255907d3f4cb57d5b9d457bb685cfae07',
 'source/tacex_tasks/tacex_tasks/paper_grasping/scene.py': '867b696908f1e308931c3195435257d165d8d695d0dc86314f6386aef65f0dde',
 'source/tacex_tasks/tacex_tasks/paper_grasping/state.py': 'c4c4e8a7a4b70af549f9a34e19facbdfd79370253502101e4ad9eed2b9264be5'}


BEFORE_WINDOW_SUCCESS = {'scripts/paper_grasping/_bootstrap.py': '150e19a27a93f60a82ac7f4480ab09a3ae15464f7bb8daf34de9b64a894443ac',
 'scripts/paper_grasping/evaluate_800.py': 'ea5868e46a1dde583fa93632692b8b20de79498bf7ded74726ea381a72d6330c',
 'scripts/paper_grasping/prepare_occlusion.py': '3a0465d4f6617cd672eaa705db34d3491f4478a8d64f32ede6714207819bcdf9',
 'scripts/paper_grasping/smoke.py': '921ec7142784aaef9a6947f2ab8af7377b38547e95d0df94c93974e870b7381c',
 'scripts/paper_grasping/train.py': 'dc512f46c5f5064fe120dc9ea312a84129d2aa966919ead1f9f0dc142a2c6edb',
 'scripts/paper_grasping/train_occlusion_predictor.py': '3ae240696fe44c5ea158a1dd78699e8b86cdbdcd4bd713560cf575a6d1f6f368',
 'source/tacex_tasks/tacex_tasks/paper_grasping/__init__.py': 'dc90026e8c576959ab41b65f8c29445eb8d2ec214defa965f956b55fb8220adc',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/__init__.py': '136bbb4cdfaf2127b7501bb6d918dd4bb347bf1be40ba05de3470458d92c7861',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_p.yaml': '64f677b0a0b90e5b825f5a76e5803442fe711ec8428a7ea8d51da34409d214d6',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_tp.yaml': '751a97b394a069b0d9ed7c3eb5848a6d02b0df266bb3a6511b7b7a3455c4a5b6',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vp.yaml': '0e137d61a5a5302d78cc7e1cbf91d5c451821cf993bfe437702e239190099781',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vtp.yaml': 'b59e84705e23258aac6a7e9e1ebb64614c6f302e9e9c24326f8adf41172b2852',
 'source/tacex_tasks/tacex_tasks/paper_grasping/artifacts.py': 'eea6d66e8d2392303d4e8e7bbc280f88e3121b6c74c64efaa6e006c0bac86828',
 'source/tacex_tasks/tacex_tasks/paper_grasping/bbox.py': '70dc4236ddc5b77411fb0a7360f4714e01489f34061b6c92e8273bbd16b16075',
 'source/tacex_tasks/tacex_tasks/paper_grasping/compatibility.py': 'dcaf2ede6c5acdd69ff5c0e4cd75cbf09d8916f1189ac65bc04dc98561692da8',
 'source/tacex_tasks/tacex_tasks/paper_grasping/control.py': '2e6cd68e0733308cee569919dcff517ebff272aa950f2db2e9207b9354a5db3e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/encoders.py': '6eb27b605daf36d6ac9a9ce1c352b30060c337919a78c84cf09d5dd318a02f4e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/env.py': '2aac37adbf8750280f68c06ec3683b3fb016a1227a069be44f7e9d2ef7d27582',
 'source/tacex_tasks/tacex_tasks/paper_grasping/evaluation.py': '16d9cc3d0cb97918befee5969231c8aeee670ffaf8c4cc0183d7fb955ee30ab3',
 'source/tacex_tasks/tacex_tasks/paper_grasping/fusion.py': 'a12a59ee1961e6df54f80ea2e719ea8c453ba8488b24926810c38f37de4d5f52',
 'source/tacex_tasks/tacex_tasks/paper_grasping/models.py': '291da5fea7d54d2b6739f168f2195569b6c12f546eafed1fa7453ba4500bf294',
 'source/tacex_tasks/tacex_tasks/paper_grasping/occlusion.py': '56c686700785736f06744a892c8594bb4fae6e1dd02880c04e2afae4ec681981',
 'source/tacex_tasks/tacex_tasks/paper_grasping/ppo.py': 'f3ee18feb8c34c66df81ff43608f1de2e685221507d9b4112ecc982d64ab625e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/protocol.py': 'b14a73a26c8295e9939398aeff69a14dd22bf65652a5d47047f3aa669dbc8d62',
 'source/tacex_tasks/tacex_tasks/paper_grasping/runtime.py': 'f44640cc0409941e91836f9f6eb890d255907d3f4cb57d5b9d457bb685cfae07',
 'source/tacex_tasks/tacex_tasks/paper_grasping/scene.py': '867b696908f1e308931c3195435257d165d8d695d0dc86314f6386aef65f0dde',
 'source/tacex_tasks/tacex_tasks/paper_grasping/state.py': 'c4c4e8a7a4b70af549f9a34e19facbdfd79370253502101e4ad9eed2b9264be5'}

AFTER_WINDOW_SUCCESS = {'scripts/paper_grasping/_bootstrap.py': '150e19a27a93f60a82ac7f4480ab09a3ae15464f7bb8daf34de9b64a894443ac',
 'scripts/paper_grasping/evaluate_800.py': 'ea5868e46a1dde583fa93632692b8b20de79498bf7ded74726ea381a72d6330c',
 'scripts/paper_grasping/prepare_occlusion.py': '3a0465d4f6617cd672eaa705db34d3491f4478a8d64f32ede6714207819bcdf9',
 'scripts/paper_grasping/smoke.py': '921ec7142784aaef9a6947f2ab8af7377b38547e95d0df94c93974e870b7381c',
 'scripts/paper_grasping/train.py': 'dc512f46c5f5064fe120dc9ea312a84129d2aa966919ead1f9f0dc142a2c6edb',
 'scripts/paper_grasping/train_occlusion_predictor.py': '3ae240696fe44c5ea158a1dd78699e8b86cdbdcd4bd713560cf575a6d1f6f368',
 'source/tacex_tasks/tacex_tasks/paper_grasping/__init__.py': 'dc90026e8c576959ab41b65f8c29445eb8d2ec214defa965f956b55fb8220adc',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/__init__.py': '136bbb4cdfaf2127b7501bb6d918dd4bb347bf1be40ba05de3470458d92c7861',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_p.yaml': '64f677b0a0b90e5b825f5a76e5803442fe711ec8428a7ea8d51da34409d214d6',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_tp.yaml': '751a97b394a069b0d9ed7c3eb5848a6d02b0df266bb3a6511b7b7a3455c4a5b6',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vp.yaml': '0e137d61a5a5302d78cc7e1cbf91d5c451821cf993bfe437702e239190099781',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vtp.yaml': 'b59e84705e23258aac6a7e9e1ebb64614c6f302e9e9c24326f8adf41172b2852',
 'source/tacex_tasks/tacex_tasks/paper_grasping/artifacts.py': 'eea6d66e8d2392303d4e8e7bbc280f88e3121b6c74c64efaa6e006c0bac86828',
 'source/tacex_tasks/tacex_tasks/paper_grasping/bbox.py': '70dc4236ddc5b77411fb0a7360f4714e01489f34061b6c92e8273bbd16b16075',
 'source/tacex_tasks/tacex_tasks/paper_grasping/control.py': '2e6cd68e0733308cee569919dcff517ebff272aa950f2db2e9207b9354a5db3e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/encoders.py': '6eb27b605daf36d6ac9a9ce1c352b30060c337919a78c84cf09d5dd318a02f4e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/env.py': '93f42f49c389be4c89c91430002b0eca0639e09cf7df48623e1c12b307168e2b',
 'source/tacex_tasks/tacex_tasks/paper_grasping/evaluation.py': '16d9cc3d0cb97918befee5969231c8aeee670ffaf8c4cc0183d7fb955ee30ab3',
 'source/tacex_tasks/tacex_tasks/paper_grasping/fusion.py': 'a12a59ee1961e6df54f80ea2e719ea8c453ba8488b24926810c38f37de4d5f52',
 'source/tacex_tasks/tacex_tasks/paper_grasping/models.py': '291da5fea7d54d2b6739f168f2195569b6c12f546eafed1fa7453ba4500bf294',
 'source/tacex_tasks/tacex_tasks/paper_grasping/occlusion.py': '56c686700785736f06744a892c8594bb4fae6e1dd02880c04e2afae4ec681981',
 'source/tacex_tasks/tacex_tasks/paper_grasping/ppo.py': '3d035285f86d5ca93eb23d9574ab654548aa970fe4c443eea84b13c7842bacf9',
 'source/tacex_tasks/tacex_tasks/paper_grasping/protocol.py': 'b14a73a26c8295e9939398aeff69a14dd22bf65652a5d47047f3aa669dbc8d62',
 'source/tacex_tasks/tacex_tasks/paper_grasping/runtime.py': 'f44640cc0409941e91836f9f6eb890d255907d3f4cb57d5b9d457bb685cfae07',
 'source/tacex_tasks/tacex_tasks/paper_grasping/scene.py': '867b696908f1e308931c3195435257d165d8d695d0dc86314f6386aef65f0dde',
 'source/tacex_tasks/tacex_tasks/paper_grasping/state.py': 'c4c4e8a7a4b70af549f9a34e19facbdfd79370253502101e4ad9eed2b9264be5'}


BEFORE_TERMINAL_REWARD = {'scripts/paper_grasping/_bootstrap.py': '150e19a27a93f60a82ac7f4480ab09a3ae15464f7bb8daf34de9b64a894443ac',
 'scripts/paper_grasping/evaluate_800.py': 'ea5868e46a1dde583fa93632692b8b20de79498bf7ded74726ea381a72d6330c',
 'scripts/paper_grasping/prepare_occlusion.py': '3a0465d4f6617cd672eaa705db34d3491f4478a8d64f32ede6714207819bcdf9',
 'scripts/paper_grasping/smoke.py': '921ec7142784aaef9a6947f2ab8af7377b38547e95d0df94c93974e870b7381c',
 'scripts/paper_grasping/train.py': 'dc512f46c5f5064fe120dc9ea312a84129d2aa966919ead1f9f0dc142a2c6edb',
 'scripts/paper_grasping/train_occlusion_predictor.py': '3ae240696fe44c5ea158a1dd78699e8b86cdbdcd4bd713560cf575a6d1f6f368',
 'source/tacex_tasks/tacex_tasks/paper_grasping/__init__.py': 'dc90026e8c576959ab41b65f8c29445eb8d2ec214defa965f956b55fb8220adc',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/__init__.py': '136bbb4cdfaf2127b7501bb6d918dd4bb347bf1be40ba05de3470458d92c7861',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_p.yaml': '64f677b0a0b90e5b825f5a76e5803442fe711ec8428a7ea8d51da34409d214d6',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_tp.yaml': '751a97b394a069b0d9ed7c3eb5848a6d02b0df266bb3a6511b7b7a3455c4a5b6',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vp.yaml': '0e137d61a5a5302d78cc7e1cbf91d5c451821cf993bfe437702e239190099781',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vtp.yaml': 'b59e84705e23258aac6a7e9e1ebb64614c6f302e9e9c24326f8adf41172b2852',
 'source/tacex_tasks/tacex_tasks/paper_grasping/artifacts.py': 'eea6d66e8d2392303d4e8e7bbc280f88e3121b6c74c64efaa6e006c0bac86828',
 'source/tacex_tasks/tacex_tasks/paper_grasping/bbox.py': '70dc4236ddc5b77411fb0a7360f4714e01489f34061b6c92e8273bbd16b16075',
 'source/tacex_tasks/tacex_tasks/paper_grasping/compatibility.py': '1f2b77ffc7b3400d45dbe7c3e9e5ec3d71b6e49c083a7b5458b63404f3fcba4f',
 'source/tacex_tasks/tacex_tasks/paper_grasping/control.py': '2e6cd68e0733308cee569919dcff517ebff272aa950f2db2e9207b9354a5db3e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/encoders.py': '6eb27b605daf36d6ac9a9ce1c352b30060c337919a78c84cf09d5dd318a02f4e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/env.py': '93f42f49c389be4c89c91430002b0eca0639e09cf7df48623e1c12b307168e2b',
 'source/tacex_tasks/tacex_tasks/paper_grasping/evaluation.py': '16d9cc3d0cb97918befee5969231c8aeee670ffaf8c4cc0183d7fb955ee30ab3',
 'source/tacex_tasks/tacex_tasks/paper_grasping/fusion.py': 'a12a59ee1961e6df54f80ea2e719ea8c453ba8488b24926810c38f37de4d5f52',
 'source/tacex_tasks/tacex_tasks/paper_grasping/models.py': '291da5fea7d54d2b6739f168f2195569b6c12f546eafed1fa7453ba4500bf294',
 'source/tacex_tasks/tacex_tasks/paper_grasping/occlusion.py': '56c686700785736f06744a892c8594bb4fae6e1dd02880c04e2afae4ec681981',
 'source/tacex_tasks/tacex_tasks/paper_grasping/ppo.py': '3d035285f86d5ca93eb23d9574ab654548aa970fe4c443eea84b13c7842bacf9',
 'source/tacex_tasks/tacex_tasks/paper_grasping/protocol.py': 'b14a73a26c8295e9939398aeff69a14dd22bf65652a5d47047f3aa669dbc8d62',
 'source/tacex_tasks/tacex_tasks/paper_grasping/runtime.py': 'f44640cc0409941e91836f9f6eb890d255907d3f4cb57d5b9d457bb685cfae07',
 'source/tacex_tasks/tacex_tasks/paper_grasping/scene.py': '867b696908f1e308931c3195435257d165d8d695d0dc86314f6386aef65f0dde',
 'source/tacex_tasks/tacex_tasks/paper_grasping/state.py': 'c4c4e8a7a4b70af549f9a34e19facbdfd79370253502101e4ad9eed2b9264be5'}

AFTER_TERMINAL_REWARD = {'scripts/paper_grasping/_bootstrap.py': '17b512e8dd3826eb5eb22e96e1811cb1a8deca1c5d49bd0f599e2f6bc6d64bc1',
 'scripts/paper_grasping/evaluate_800.py': '660112ac8153cd5760f2eeba14d2cb35fafa4d62616950cae37078d05c7c7ae0',
 'scripts/paper_grasping/prepare_occlusion.py': '875a826a1e0a756d651930a9c38164b9e4daa6770f7e3d9b8eaef42f06cf209b',
 'scripts/paper_grasping/smoke.py': '33e722feae7cd44c4e28333038b2c748af366c7d3b2391b821d659137e16b1a9',
 'scripts/paper_grasping/train.py': 'dc512f46c5f5064fe120dc9ea312a84129d2aa966919ead1f9f0dc142a2c6edb',
 'scripts/paper_grasping/train_occlusion_predictor.py': '3ae240696fe44c5ea158a1dd78699e8b86cdbdcd4bd713560cf575a6d1f6f368',
 'source/tacex_tasks/tacex_tasks/paper_grasping/__init__.py': 'a8dfd24bfd70325b81fc1e404792790d3e3c1da943c6ce8715569e988f1d16b2',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/__init__.py': '136bbb4cdfaf2127b7501bb6d918dd4bb347bf1be40ba05de3470458d92c7861',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_p.yaml': '64f677b0a0b90e5b825f5a76e5803442fe711ec8428a7ea8d51da34409d214d6',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_tp.yaml': '751a97b394a069b0d9ed7c3eb5848a6d02b0df266bb3a6511b7b7a3455c4a5b6',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vp.yaml': '0e137d61a5a5302d78cc7e1cbf91d5c451821cf993bfe437702e239190099781',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vtp.yaml': 'b59e84705e23258aac6a7e9e1ebb64614c6f302e9e9c24326f8adf41172b2852',
 'source/tacex_tasks/tacex_tasks/paper_grasping/artifacts.py': '4b8d2a38e3f281ac0df387b92801c619c4f96ad52606f5948392e11048958549',
 'source/tacex_tasks/tacex_tasks/paper_grasping/bbox.py': '70dc4236ddc5b77411fb0a7360f4714e01489f34061b6c92e8273bbd16b16075',
 'source/tacex_tasks/tacex_tasks/paper_grasping/control.py': '2e6cd68e0733308cee569919dcff517ebff272aa950f2db2e9207b9354a5db3e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/encoders.py': '6eb27b605daf36d6ac9a9ce1c352b30060c337919a78c84cf09d5dd318a02f4e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/env.py': '0d1a526dd3daabdc23ed8003ad7b9c38e09b2ad6d30dbb2e8ac5c6ef1f4acef5',
 'source/tacex_tasks/tacex_tasks/paper_grasping/evaluation.py': '16d9cc3d0cb97918befee5969231c8aeee670ffaf8c4cc0183d7fb955ee30ab3',
 'source/tacex_tasks/tacex_tasks/paper_grasping/fusion.py': 'a12a59ee1961e6df54f80ea2e719ea8c453ba8488b24926810c38f37de4d5f52',
 'source/tacex_tasks/tacex_tasks/paper_grasping/models.py': '291da5fea7d54d2b6739f168f2195569b6c12f546eafed1fa7453ba4500bf294',
 'source/tacex_tasks/tacex_tasks/paper_grasping/occlusion.py': '56c686700785736f06744a892c8594bb4fae6e1dd02880c04e2afae4ec681981',
 'source/tacex_tasks/tacex_tasks/paper_grasping/ppo.py': '3d035285f86d5ca93eb23d9574ab654548aa970fe4c443eea84b13c7842bacf9',
 'source/tacex_tasks/tacex_tasks/paper_grasping/protocol.py': '41fe24561116892cdc0d551ebfb12a8897f63cc09321e34343fdbcbcede4bdb5',
 'source/tacex_tasks/tacex_tasks/paper_grasping/runtime.py': 'bbec4157143efcf1e2c03b3ce2c9f0b8c86928ef64e5a7c977e7f517b6b4874a',
 'source/tacex_tasks/tacex_tasks/paper_grasping/scene.py': 'a8cd2bdad837e349135e6f5910c92ccd242b0ade2684a094cb7a65639f19f36f',
 'source/tacex_tasks/tacex_tasks/paper_grasping/state.py': '4ad17308705ab48a34041c18457fbdce2be78a883cde73e40a5a9a246844991d'}


BEFORE_VISUOTACTILE_RL = {**AFTER_GELFUSION, SELF_PATH: "af39e456a8677a6b4282f0b49a590f695060c67a098935c6678d6afa39c7f33b"}
AFTER_VISUOTACTILE_RL = {
    "source/tacex_tasks/tacex_tasks/paper_grasping/__init__.py": "8e97818a6c8d11a92afc6907f75b724cd2e4c8fcff56eabed24018abfd40b8c0",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/__init__.py": "136bbb4cdfaf2127b7501bb6d918dd4bb347bf1be40ba05de3470458d92c7861",
    "source/tacex_tasks/tacex_tasks/paper_grasping/artifacts.py": "f5d30d846d9b3c7e5fe169bec22ff0ad277dd9d4fd8d542849e25c07608d5251",
    "source/tacex_tasks/tacex_tasks/paper_grasping/bbox.py": "70dc4236ddc5b77411fb0a7360f4714e01489f34061b6c92e8273bbd16b16075",
    "source/tacex_tasks/tacex_tasks/paper_grasping/control.py": "2e6cd68e0733308cee569919dcff517ebff272aa950f2db2e9207b9354a5db3e",
    "source/tacex_tasks/tacex_tasks/paper_grasping/encoders.py": "6eb27b605daf36d6ac9a9ce1c352b30060c337919a78c84cf09d5dd318a02f4e",
    "source/tacex_tasks/tacex_tasks/paper_grasping/env.py": "a0d27b32868839128a6a30b167aa5154d7644dde867189502b78d3f9e899cb65",
    "source/tacex_tasks/tacex_tasks/paper_grasping/evaluation.py": "788b386b9b6d2671408dd6f43ad477ac344c52e051d75fffc93c6aca02dae529",
    "source/tacex_tasks/tacex_tasks/paper_grasping/fusion.py": "a12a59ee1961e6df54f80ea2e719ea8c453ba8488b24926810c38f37de4d5f52",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/__init__.py": "f779cdd2d3d905eb4aa1b5d08b44dd52ad0dd0ff78a59e05cf2edded04d14b54",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/__init__.py": "28eeb51b80eef72815477f7c736ac465d38546fa3ccca539e1083837a46ad0c3",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/actor.py": "1cc6df31747cdbaa4b5f5ca0f8dfec8b049b407a94769df16a505efdf514d5c2",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/agents/__init__.py": "bfa9bed2755a01727974aea4b98abeb7600ccee81e242f3e0e9f58084cf02582",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/config.py": "b16b46b29182abea5050a4839d7b4849ec0cfaaca5f8cd5de9ee482eebe4ffc7",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/observations.py": "416af64329f86efc2d4837afe2275f0f071229ce3a3e6899e3ae0b0d3a07eefa",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/registration.py": "b095ee8539414d275e75cd09624b9be0f6210a78c4b623f76bdfb156e90b8a48",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/__init__.py": "87861cf157188698dca8a7fda29b1d7b9272d3b9b2152b006713b1eb80f89dab",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/actor.py": "19e4e6bca12ba3f9b7c38fe5c0ecfd48eaaa3f9af671052ce983651ac3b7e4eb",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/agents/__init__.py": "5e2f6878853d93899252dfca3dd83d50099393023b6a3fad06fba9fe3946e1c7",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/config.py": "1388592c19bbf1ea4c514f62346cfcf56222aea346b4ea26d1852cb600807a3f",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/observations.py": "0a5f5fb33619c521089780f5bf8e5271cec7edeaef9e3c04088ff4866412a484",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/registration.py": "bbe3b4fe551adc1ea26726ce7c91d2d3016f6926397b7d93a717260a3341bad3",
    "source/tacex_tasks/tacex_tasks/paper_grasping/models.py": "3a4d590d29f265d69e2dad16ed53336fb062badad0859feaf421443cb1528545",
    "source/tacex_tasks/tacex_tasks/paper_grasping/occlusion.py": "56c686700785736f06744a892c8594bb4fae6e1dd02880c04e2afae4ec681981",
    "source/tacex_tasks/tacex_tasks/paper_grasping/ppo.py": "3d035285f86d5ca93eb23d9574ab654548aa970fe4c443eea84b13c7842bacf9",
    "source/tacex_tasks/tacex_tasks/paper_grasping/protocol.py": "40c6e2330af952c479e1ad0d10b552017d2ec3c44fd34bb6400a55196d521ff0",
    "source/tacex_tasks/tacex_tasks/paper_grasping/runtime.py": "858cfb4149402822269d40f77a2b4c710e70b866843580621fa0e1185e4d6174",
    "source/tacex_tasks/tacex_tasks/paper_grasping/scene.py": "8bf6e03441c9fa21999c9f8f0244926aab1681807ad92ce6625424bd61a4d5af",
    "source/tacex_tasks/tacex_tasks/paper_grasping/state.py": "4ad17308705ab48a34041c18457fbdce2be78a883cde73e40a5a9a246844991d",
    "source/tacex_tasks/tacex_tasks/paper_grasping/trajectory.py": "aa214f7cc802beb151dcec1207bfb3c2d4c6fe7e947421ca839a1b1f68984257",
    "source/tacex_tasks/tacex_tasks/paper_grasping/trajectory_analysis.py": "ebeb3dbce66e1c62e2a9cb6cfc9e1f199260dd7a0c60f9e56c6d9004bd44c272",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_p.yaml": "ec58d441ef5832fc63ac2e99bf5d16ffd2bd2082cfc2ac5977d1bdba912e947e",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_tp.yaml": "0787ce520844d9e80aa9d1ac75e32902e9b66d0ad76cf031447c3035c14916eb",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vp.yaml": "9156ebfcc677620ef9f8651e58a488f00362fe0304a1f90f1a5ca4468f42f72c",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vtp.yaml": "58f36b21b11baaa0f0321a1110ef69e8037fd7572075b1c7352ddded7e0328a7",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/agents/ppo.yaml": "9fc41a19abdefe93a035f505c8b29526b7b9cdcbc3354b42143e610d5938560d",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/agents/ppo.yaml": "a5a094c6bccc1077918326ee933e31085b8f3d5182df91953d76357a0f004fb3",
    "scripts/paper_grasping/_bootstrap.py": "a468a2271762af30716f0f4c72bc86ce80ce4948ff1d7774452f3401346dd08d",
    "scripts/paper_grasping/analyze_trajectories.py": "984c8236a2a039b049bee26994e0c44e5d303426ea3f3d1489ceede4ee21a73a",
    "scripts/paper_grasping/evaluate_800.py": "6a70f18883626c86f4e271d543e676a68841f3668d65003cf28f7cd1fd2fc427",
    "scripts/paper_grasping/evaluate_grid.py": "7494638ee99507ce39e169a3ff8bc6b55d1ac9e96fecbb955a1c463c030b2451",
    "scripts/paper_grasping/prepare_occlusion.py": "3308fb19b368c3676200875fe49debf7d95a30768dd4fb2bc6c6c781ecde2dc4",
    "scripts/paper_grasping/smoke.py": "21ca752c2417202137fcefa0448cfa4c79ce3b12b9acb8ae914e97e0fc5645bc",
    "scripts/paper_grasping/train.py": "d5399b5c194b406f81bf64a18a1c1000044e96563860cea7fccef9a8e6958cdf",
    "scripts/paper_grasping/train_occlusion_predictor.py": "3ae240696fe44c5ea158a1dd78699e8b86cdbdcd4bd713560cf575a6d1f6f368"
}


BEFORE_GUI_CONTRACT = {'scripts/paper_grasping/_bootstrap.py': '17b512e8dd3826eb5eb22e96e1811cb1a8deca1c5d49bd0f599e2f6bc6d64bc1',
 'scripts/paper_grasping/evaluate_800.py': '660112ac8153cd5760f2eeba14d2cb35fafa4d62616950cae37078d05c7c7ae0',
 'scripts/paper_grasping/prepare_occlusion.py': '875a826a1e0a756d651930a9c38164b9e4daa6770f7e3d9b8eaef42f06cf209b',
 'scripts/paper_grasping/smoke.py': '33e722feae7cd44c4e28333038b2c748af366c7d3b2391b821d659137e16b1a9',
 'scripts/paper_grasping/train.py': 'dc512f46c5f5064fe120dc9ea312a84129d2aa966919ead1f9f0dc142a2c6edb',
 'scripts/paper_grasping/train_occlusion_predictor.py': '3ae240696fe44c5ea158a1dd78699e8b86cdbdcd4bd713560cf575a6d1f6f368',
 'source/tacex_tasks/tacex_tasks/paper_grasping/__init__.py': 'a8dfd24bfd70325b81fc1e404792790d3e3c1da943c6ce8715569e988f1d16b2',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/__init__.py': '136bbb4cdfaf2127b7501bb6d918dd4bb347bf1be40ba05de3470458d92c7861',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_p.yaml': '64f677b0a0b90e5b825f5a76e5803442fe711ec8428a7ea8d51da34409d214d6',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_tp.yaml': '751a97b394a069b0d9ed7c3eb5848a6d02b0df266bb3a6511b7b7a3455c4a5b6',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vp.yaml': '0e137d61a5a5302d78cc7e1cbf91d5c451821cf993bfe437702e239190099781',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vtp.yaml': 'b59e84705e23258aac6a7e9e1ebb64614c6f302e9e9c24326f8adf41172b2852',
 'source/tacex_tasks/tacex_tasks/paper_grasping/artifacts.py': '4b8d2a38e3f281ac0df387b92801c619c4f96ad52606f5948392e11048958549',
 'source/tacex_tasks/tacex_tasks/paper_grasping/bbox.py': '70dc4236ddc5b77411fb0a7360f4714e01489f34061b6c92e8273bbd16b16075',
 'source/tacex_tasks/tacex_tasks/paper_grasping/compatibility.py': 'aabd32de2e87b6ac9547eb51b747c439331a4f4c4a827c445da148243bee3142',
 'source/tacex_tasks/tacex_tasks/paper_grasping/control.py': '2e6cd68e0733308cee569919dcff517ebff272aa950f2db2e9207b9354a5db3e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/encoders.py': '6eb27b605daf36d6ac9a9ce1c352b30060c337919a78c84cf09d5dd318a02f4e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/env.py': '0d1a526dd3daabdc23ed8003ad7b9c38e09b2ad6d30dbb2e8ac5c6ef1f4acef5',
 'source/tacex_tasks/tacex_tasks/paper_grasping/evaluation.py': '16d9cc3d0cb97918befee5969231c8aeee670ffaf8c4cc0183d7fb955ee30ab3',
 'source/tacex_tasks/tacex_tasks/paper_grasping/fusion.py': 'a12a59ee1961e6df54f80ea2e719ea8c453ba8488b24926810c38f37de4d5f52',
 'source/tacex_tasks/tacex_tasks/paper_grasping/models.py': '291da5fea7d54d2b6739f168f2195569b6c12f546eafed1fa7453ba4500bf294',
 'source/tacex_tasks/tacex_tasks/paper_grasping/occlusion.py': '56c686700785736f06744a892c8594bb4fae6e1dd02880c04e2afae4ec681981',
 'source/tacex_tasks/tacex_tasks/paper_grasping/ppo.py': '3d035285f86d5ca93eb23d9574ab654548aa970fe4c443eea84b13c7842bacf9',
 'source/tacex_tasks/tacex_tasks/paper_grasping/protocol.py': '41fe24561116892cdc0d551ebfb12a8897f63cc09321e34343fdbcbcede4bdb5',
 'source/tacex_tasks/tacex_tasks/paper_grasping/runtime.py': 'bbec4157143efcf1e2c03b3ce2c9f0b8c86928ef64e5a7c977e7f517b6b4874a',
 'source/tacex_tasks/tacex_tasks/paper_grasping/scene.py': 'a8cd2bdad837e349135e6f5910c92ccd242b0ade2684a094cb7a65639f19f36f',
 'source/tacex_tasks/tacex_tasks/paper_grasping/state.py': '4ad17308705ab48a34041c18457fbdce2be78a883cde73e40a5a9a246844991d'}

AFTER_GUI_CONTRACT = {'scripts/paper_grasping/_bootstrap.py': '17b512e8dd3826eb5eb22e96e1811cb1a8deca1c5d49bd0f599e2f6bc6d64bc1',
 'scripts/paper_grasping/evaluate_800.py': 'c2ca0fe1f73233626bb20c145c5f97f475be3f1f651dfddcdf14f049f049da83',
 'scripts/paper_grasping/prepare_occlusion.py': '875a826a1e0a756d651930a9c38164b9e4daa6770f7e3d9b8eaef42f06cf209b',
 'scripts/paper_grasping/smoke.py': '33e722feae7cd44c4e28333038b2c748af366c7d3b2391b821d659137e16b1a9',
 'scripts/paper_grasping/train.py': 'dc512f46c5f5064fe120dc9ea312a84129d2aa966919ead1f9f0dc142a2c6edb',
 'scripts/paper_grasping/train_occlusion_predictor.py': '3ae240696fe44c5ea158a1dd78699e8b86cdbdcd4bd713560cf575a6d1f6f368',
 'source/tacex_tasks/tacex_tasks/paper_grasping/__init__.py': 'a8dfd24bfd70325b81fc1e404792790d3e3c1da943c6ce8715569e988f1d16b2',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/__init__.py': '136bbb4cdfaf2127b7501bb6d918dd4bb347bf1be40ba05de3470458d92c7861',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_p.yaml': '64f677b0a0b90e5b825f5a76e5803442fe711ec8428a7ea8d51da34409d214d6',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_tp.yaml': '751a97b394a069b0d9ed7c3eb5848a6d02b0df266bb3a6511b7b7a3455c4a5b6',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vp.yaml': '0e137d61a5a5302d78cc7e1cbf91d5c451821cf993bfe437702e239190099781',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vtp.yaml': 'b59e84705e23258aac6a7e9e1ebb64614c6f302e9e9c24326f8adf41172b2852',
 'source/tacex_tasks/tacex_tasks/paper_grasping/artifacts.py': '4b8d2a38e3f281ac0df387b92801c619c4f96ad52606f5948392e11048958549',
 'source/tacex_tasks/tacex_tasks/paper_grasping/bbox.py': '70dc4236ddc5b77411fb0a7360f4714e01489f34061b6c92e8273bbd16b16075',
 'source/tacex_tasks/tacex_tasks/paper_grasping/control.py': '2e6cd68e0733308cee569919dcff517ebff272aa950f2db2e9207b9354a5db3e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/encoders.py': '6eb27b605daf36d6ac9a9ce1c352b30060c337919a78c84cf09d5dd318a02f4e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/env.py': '3c6daaf4da70eac1e1c8bbca7b6bc8092f696957cdc3cef2462cfd7aa09a8d55',
 'source/tacex_tasks/tacex_tasks/paper_grasping/evaluation.py': '16d9cc3d0cb97918befee5969231c8aeee670ffaf8c4cc0183d7fb955ee30ab3',
 'source/tacex_tasks/tacex_tasks/paper_grasping/fusion.py': 'a12a59ee1961e6df54f80ea2e719ea8c453ba8488b24926810c38f37de4d5f52',
 'source/tacex_tasks/tacex_tasks/paper_grasping/models.py': '291da5fea7d54d2b6739f168f2195569b6c12f546eafed1fa7453ba4500bf294',
 'source/tacex_tasks/tacex_tasks/paper_grasping/occlusion.py': '56c686700785736f06744a892c8594bb4fae6e1dd02880c04e2afae4ec681981',
 'source/tacex_tasks/tacex_tasks/paper_grasping/ppo.py': '3d035285f86d5ca93eb23d9574ab654548aa970fe4c443eea84b13c7842bacf9',
 'source/tacex_tasks/tacex_tasks/paper_grasping/protocol.py': '41fe24561116892cdc0d551ebfb12a8897f63cc09321e34343fdbcbcede4bdb5',
 'source/tacex_tasks/tacex_tasks/paper_grasping/runtime.py': 'bbec4157143efcf1e2c03b3ce2c9f0b8c86928ef64e5a7c977e7f517b6b4874a',
 'source/tacex_tasks/tacex_tasks/paper_grasping/scene.py': 'a8cd2bdad837e349135e6f5910c92ccd242b0ade2684a094cb7a65639f19f36f',
 'source/tacex_tasks/tacex_tasks/paper_grasping/state.py': '4ad17308705ab48a34041c18457fbdce2be78a883cde73e40a5a9a246844991d'}


BEFORE_TRAJECTORY_DIAGNOSTICS = {'scripts/paper_grasping/_bootstrap.py': '17b512e8dd3826eb5eb22e96e1811cb1a8deca1c5d49bd0f599e2f6bc6d64bc1',
 'scripts/paper_grasping/evaluate_800.py': 'c2ca0fe1f73233626bb20c145c5f97f475be3f1f651dfddcdf14f049f049da83',
 'scripts/paper_grasping/prepare_occlusion.py': '875a826a1e0a756d651930a9c38164b9e4daa6770f7e3d9b8eaef42f06cf209b',
 'scripts/paper_grasping/smoke.py': '33e722feae7cd44c4e28333038b2c748af366c7d3b2391b821d659137e16b1a9',
 'scripts/paper_grasping/train.py': 'dc512f46c5f5064fe120dc9ea312a84129d2aa966919ead1f9f0dc142a2c6edb',
 'scripts/paper_grasping/train_occlusion_predictor.py': '3ae240696fe44c5ea158a1dd78699e8b86cdbdcd4bd713560cf575a6d1f6f368',
 'source/tacex_tasks/tacex_tasks/paper_grasping/__init__.py': 'a8dfd24bfd70325b81fc1e404792790d3e3c1da943c6ce8715569e988f1d16b2',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/__init__.py': '136bbb4cdfaf2127b7501bb6d918dd4bb347bf1be40ba05de3470458d92c7861',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_p.yaml': '64f677b0a0b90e5b825f5a76e5803442fe711ec8428a7ea8d51da34409d214d6',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_tp.yaml': '751a97b394a069b0d9ed7c3eb5848a6d02b0df266bb3a6511b7b7a3455c4a5b6',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vp.yaml': '0e137d61a5a5302d78cc7e1cbf91d5c451821cf993bfe437702e239190099781',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vtp.yaml': 'b59e84705e23258aac6a7e9e1ebb64614c6f302e9e9c24326f8adf41172b2852',
 'source/tacex_tasks/tacex_tasks/paper_grasping/artifacts.py': '4b8d2a38e3f281ac0df387b92801c619c4f96ad52606f5948392e11048958549',
 'source/tacex_tasks/tacex_tasks/paper_grasping/bbox.py': '70dc4236ddc5b77411fb0a7360f4714e01489f34061b6c92e8273bbd16b16075',
 'source/tacex_tasks/tacex_tasks/paper_grasping/compatibility.py': 'c1c68ef42bc981babfb7fe607e8a114d70e7e277ad65026010c44b9773f3f76f',
 'source/tacex_tasks/tacex_tasks/paper_grasping/control.py': '2e6cd68e0733308cee569919dcff517ebff272aa950f2db2e9207b9354a5db3e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/encoders.py': '6eb27b605daf36d6ac9a9ce1c352b30060c337919a78c84cf09d5dd318a02f4e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/env.py': '3c6daaf4da70eac1e1c8bbca7b6bc8092f696957cdc3cef2462cfd7aa09a8d55',
 'source/tacex_tasks/tacex_tasks/paper_grasping/evaluation.py': '16d9cc3d0cb97918befee5969231c8aeee670ffaf8c4cc0183d7fb955ee30ab3',
 'source/tacex_tasks/tacex_tasks/paper_grasping/fusion.py': 'a12a59ee1961e6df54f80ea2e719ea8c453ba8488b24926810c38f37de4d5f52',
 'source/tacex_tasks/tacex_tasks/paper_grasping/models.py': '291da5fea7d54d2b6739f168f2195569b6c12f546eafed1fa7453ba4500bf294',
 'source/tacex_tasks/tacex_tasks/paper_grasping/occlusion.py': '56c686700785736f06744a892c8594bb4fae6e1dd02880c04e2afae4ec681981',
 'source/tacex_tasks/tacex_tasks/paper_grasping/ppo.py': '3d035285f86d5ca93eb23d9574ab654548aa970fe4c443eea84b13c7842bacf9',
 'source/tacex_tasks/tacex_tasks/paper_grasping/protocol.py': '41fe24561116892cdc0d551ebfb12a8897f63cc09321e34343fdbcbcede4bdb5',
 'source/tacex_tasks/tacex_tasks/paper_grasping/runtime.py': 'bbec4157143efcf1e2c03b3ce2c9f0b8c86928ef64e5a7c977e7f517b6b4874a',
 'source/tacex_tasks/tacex_tasks/paper_grasping/scene.py': 'a8cd2bdad837e349135e6f5910c92ccd242b0ade2684a094cb7a65639f19f36f',
 'source/tacex_tasks/tacex_tasks/paper_grasping/state.py': '4ad17308705ab48a34041c18457fbdce2be78a883cde73e40a5a9a246844991d'}

AFTER_TRAJECTORY_DIAGNOSTICS = {'scripts/paper_grasping/_bootstrap.py': '17b512e8dd3826eb5eb22e96e1811cb1a8deca1c5d49bd0f599e2f6bc6d64bc1',
 'scripts/paper_grasping/analyze_trajectories.py': '984c8236a2a039b049bee26994e0c44e5d303426ea3f3d1489ceede4ee21a73a',
 'scripts/paper_grasping/evaluate_800.py': '1690b66b3438096c410b050a464063dcc137361c691d167f7d7ea7fa3f14e1f4',
 'scripts/paper_grasping/prepare_occlusion.py': '875a826a1e0a756d651930a9c38164b9e4daa6770f7e3d9b8eaef42f06cf209b',
 'scripts/paper_grasping/smoke.py': '33e722feae7cd44c4e28333038b2c748af366c7d3b2391b821d659137e16b1a9',
 'scripts/paper_grasping/train.py': 'dc512f46c5f5064fe120dc9ea312a84129d2aa966919ead1f9f0dc142a2c6edb',
 'scripts/paper_grasping/train_occlusion_predictor.py': '3ae240696fe44c5ea158a1dd78699e8b86cdbdcd4bd713560cf575a6d1f6f368',
 'source/tacex_tasks/tacex_tasks/paper_grasping/__init__.py': 'a8dfd24bfd70325b81fc1e404792790d3e3c1da943c6ce8715569e988f1d16b2',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/__init__.py': '136bbb4cdfaf2127b7501bb6d918dd4bb347bf1be40ba05de3470458d92c7861',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_p.yaml': '64f677b0a0b90e5b825f5a76e5803442fe711ec8428a7ea8d51da34409d214d6',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_tp.yaml': '751a97b394a069b0d9ed7c3eb5848a6d02b0df266bb3a6511b7b7a3455c4a5b6',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vp.yaml': '0e137d61a5a5302d78cc7e1cbf91d5c451821cf993bfe437702e239190099781',
 'source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vtp.yaml': 'b59e84705e23258aac6a7e9e1ebb64614c6f302e9e9c24326f8adf41172b2852',
 'source/tacex_tasks/tacex_tasks/paper_grasping/artifacts.py': '4b8d2a38e3f281ac0df387b92801c619c4f96ad52606f5948392e11048958549',
 'source/tacex_tasks/tacex_tasks/paper_grasping/bbox.py': '70dc4236ddc5b77411fb0a7360f4714e01489f34061b6c92e8273bbd16b16075',
 'source/tacex_tasks/tacex_tasks/paper_grasping/control.py': '2e6cd68e0733308cee569919dcff517ebff272aa950f2db2e9207b9354a5db3e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/encoders.py': '6eb27b605daf36d6ac9a9ce1c352b30060c337919a78c84cf09d5dd318a02f4e',
 'source/tacex_tasks/tacex_tasks/paper_grasping/env.py': '0adea6ebec89a4451e478ebe1ee14ee41180319f64a933b403203b6863973246',
 'source/tacex_tasks/tacex_tasks/paper_grasping/evaluation.py': '39cbbfb193e709f0a3e4550d38423c98f4d871b6bf022c58c0fe97d101df4532',
 'source/tacex_tasks/tacex_tasks/paper_grasping/fusion.py': 'a12a59ee1961e6df54f80ea2e719ea8c453ba8488b24926810c38f37de4d5f52',
 'source/tacex_tasks/tacex_tasks/paper_grasping/models.py': '291da5fea7d54d2b6739f168f2195569b6c12f546eafed1fa7453ba4500bf294',
 'source/tacex_tasks/tacex_tasks/paper_grasping/occlusion.py': '56c686700785736f06744a892c8594bb4fae6e1dd02880c04e2afae4ec681981',
 'source/tacex_tasks/tacex_tasks/paper_grasping/ppo.py': '3d035285f86d5ca93eb23d9574ab654548aa970fe4c443eea84b13c7842bacf9',
 'source/tacex_tasks/tacex_tasks/paper_grasping/protocol.py': '41fe24561116892cdc0d551ebfb12a8897f63cc09321e34343fdbcbcede4bdb5',
 'source/tacex_tasks/tacex_tasks/paper_grasping/runtime.py': 'bbec4157143efcf1e2c03b3ce2c9f0b8c86928ef64e5a7c977e7f517b6b4874a',
 'source/tacex_tasks/tacex_tasks/paper_grasping/scene.py': 'a8cd2bdad837e349135e6f5910c92ccd242b0ade2684a094cb7a65639f19f36f',
 'source/tacex_tasks/tacex_tasks/paper_grasping/state.py': '4ad17308705ab48a34041c18457fbdce2be78a883cde73e40a5a9a246844991d',
 'source/tacex_tasks/tacex_tasks/paper_grasping/trajectory.py': '06a98f6fb9f68e812517774b6c4a3685f1b65859e7c1d0b9e7b142d7eaf2ca47',
 'source/tacex_tasks/tacex_tasks/paper_grasping/trajectory_analysis.py': '61868887485d162fe7c2500a463971025338b68f8ec92250e4f9f79642a97642'}


BEFORE_VTT = {**AFTER_VISUOTACTILE_RL, SELF_PATH: "da30864f0971e25573a37ec52f0be32ae2912e7da7417496e67fafe42431c050"}
AFTER_VTT = {
    "source/tacex_tasks/tacex_tasks/paper_grasping/__init__.py": "8e97818a6c8d11a92afc6907f75b724cd2e4c8fcff56eabed24018abfd40b8c0",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/__init__.py": "136bbb4cdfaf2127b7501bb6d918dd4bb347bf1be40ba05de3470458d92c7861",
    "source/tacex_tasks/tacex_tasks/paper_grasping/artifacts.py": "f5d30d846d9b3c7e5fe169bec22ff0ad277dd9d4fd8d542849e25c07608d5251",
    "source/tacex_tasks/tacex_tasks/paper_grasping/bbox.py": "70dc4236ddc5b77411fb0a7360f4714e01489f34061b6c92e8273bbd16b16075",
    "source/tacex_tasks/tacex_tasks/paper_grasping/control.py": "2e6cd68e0733308cee569919dcff517ebff272aa950f2db2e9207b9354a5db3e",
    "source/tacex_tasks/tacex_tasks/paper_grasping/encoders.py": "6074ecde99b6ad7277e5043340518ae78cd5e0e52ae7b9e3fcce43edcac0050c",
    "source/tacex_tasks/tacex_tasks/paper_grasping/env.py": "7048eb04248cc03cdbc6f86f21a36007ec2d2f8cdfcfbfcef45f426503e589ed",
    "source/tacex_tasks/tacex_tasks/paper_grasping/evaluation.py": "788b386b9b6d2671408dd6f43ad477ac344c52e051d75fffc93c6aca02dae529",
    "source/tacex_tasks/tacex_tasks/paper_grasping/fusion.py": "a12a59ee1961e6df54f80ea2e719ea8c453ba8488b24926810c38f37de4d5f52",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/__init__.py": "f9c8b1fe9581d34bb7c0c5f9e092f6a06faa4f825d8b5a0a4a47a3f770fdbd4c",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/__init__.py": "28eeb51b80eef72815477f7c736ac465d38546fa3ccca539e1083837a46ad0c3",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/actor.py": "1cc6df31747cdbaa4b5f5ca0f8dfec8b049b407a94769df16a505efdf514d5c2",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/agents/__init__.py": "bfa9bed2755a01727974aea4b98abeb7600ccee81e242f3e0e9f58084cf02582",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/config.py": "b16b46b29182abea5050a4839d7b4849ec0cfaaca5f8cd5de9ee482eebe4ffc7",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/observations.py": "416af64329f86efc2d4837afe2275f0f071229ce3a3e6899e3ae0b0d3a07eefa",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/registration.py": "b095ee8539414d275e75cd09624b9be0f6210a78c4b623f76bdfb156e90b8a48",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/__init__.py": "87861cf157188698dca8a7fda29b1d7b9272d3b9b2152b006713b1eb80f89dab",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/actor.py": "19e4e6bca12ba3f9b7c38fe5c0ecfd48eaaa3f9af671052ce983651ac3b7e4eb",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/agents/__init__.py": "5e2f6878853d93899252dfca3dd83d50099393023b6a3fad06fba9fe3946e1c7",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/config.py": "1388592c19bbf1ea4c514f62346cfcf56222aea346b4ea26d1852cb600807a3f",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/observations.py": "0a5f5fb33619c521089780f5bf8e5271cec7edeaef9e3c04088ff4866412a484",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/registration.py": "bbe3b4fe551adc1ea26726ce7c91d2d3016f6926397b7d93a717260a3341bad3",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt/__init__.py": "7a45ab3d9b8873a3e3e6ac97325399cbbe09f898c31a311f9a92a8a43edd2e8e",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt/actor.py": "ca0bfd5fb509c452d9784ed5a70c50d3710a17aa997143adb7b414dab02c7217",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt/agents/__init__.py": "997f20c0d97721288f40bf81c39af0bc34e4442391b823e9b1c8c840c9f5c5ff",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt/auxiliary.py": "1b3559f90f77bd95ce62178d804cbe67b46fe9b5a736be535f81bc76235d695e",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt/config.py": "cd011289299cc24c3eea98f993f0658d6ca1c2d5c5396bc525bc7acfb1cebf2a",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt/observations.py": "50f68a2423459fb3a30bff1e9e399081f2f2763fc57b81526d4f3839b61f8224",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt/registration.py": "3c03c6d6991c179248cc4642e497856a7d8e53bce24969c56555af6ca298a062",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt/transformer.py": "664961ca9d9eed2548cb9d0b1619eaff71c7fd8589f6c99c5fab509744a5886c",
    "source/tacex_tasks/tacex_tasks/paper_grasping/models.py": "57f78dea5e697e371df8769b886bf602c4ddc05f50ac9dece29bc953a27079bb",
    "source/tacex_tasks/tacex_tasks/paper_grasping/occlusion.py": "56c686700785736f06744a892c8594bb4fae6e1dd02880c04e2afae4ec681981",
    "source/tacex_tasks/tacex_tasks/paper_grasping/ppo.py": "4e2df380917a902b1147356b51d7eab455ce42f9ec6d7745e197261afe335bf3",
    "source/tacex_tasks/tacex_tasks/paper_grasping/protocol.py": "40c6e2330af952c479e1ad0d10b552017d2ec3c44fd34bb6400a55196d521ff0",
    "source/tacex_tasks/tacex_tasks/paper_grasping/runtime.py": "858cfb4149402822269d40f77a2b4c710e70b866843580621fa0e1185e4d6174",
    "source/tacex_tasks/tacex_tasks/paper_grasping/scene.py": "8bf6e03441c9fa21999c9f8f0244926aab1681807ad92ce6625424bd61a4d5af",
    "source/tacex_tasks/tacex_tasks/paper_grasping/state.py": "4ad17308705ab48a34041c18457fbdce2be78a883cde73e40a5a9a246844991d",
    "source/tacex_tasks/tacex_tasks/paper_grasping/trajectory.py": "aa214f7cc802beb151dcec1207bfb3c2d4c6fe7e947421ca839a1b1f68984257",
    "source/tacex_tasks/tacex_tasks/paper_grasping/trajectory_analysis.py": "ebeb3dbce66e1c62e2a9cb6cfc9e1f199260dd7a0c60f9e56c6d9004bd44c272",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_p.yaml": "ec58d441ef5832fc63ac2e99bf5d16ffd2bd2082cfc2ac5977d1bdba912e947e",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_tp.yaml": "0787ce520844d9e80aa9d1ac75e32902e9b66d0ad76cf031447c3035c14916eb",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vp.yaml": "9156ebfcc677620ef9f8651e58a488f00362fe0304a1f90f1a5ca4468f42f72c",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vtp.yaml": "58f36b21b11baaa0f0321a1110ef69e8037fd7572075b1c7352ddded7e0328a7",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/agents/ppo.yaml": "9fc41a19abdefe93a035f505c8b29526b7b9cdcbc3354b42143e610d5938560d",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/agents/ppo.yaml": "a5a094c6bccc1077918326ee933e31085b8f3d5182df91953d76357a0f004fb3",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt/agents/ppo.yaml": "645e3b35e2fbc2672a69edd7ce8a26d12ddc66e5b86889939b4be996b9576e2b",
    "scripts/paper_grasping/_bootstrap.py": "a468a2271762af30716f0f4c72bc86ce80ce4948ff1d7774452f3401346dd08d",
    "scripts/paper_grasping/analyze_trajectories.py": "984c8236a2a039b049bee26994e0c44e5d303426ea3f3d1489ceede4ee21a73a",
    "scripts/paper_grasping/evaluate_800.py": "6a70f18883626c86f4e271d543e676a68841f3668d65003cf28f7cd1fd2fc427",
    "scripts/paper_grasping/evaluate_grid.py": "7494638ee99507ce39e169a3ff8bc6b55d1ac9e96fecbb955a1c463c030b2451",
    "scripts/paper_grasping/prepare_occlusion.py": "3308fb19b368c3676200875fe49debf7d95a30768dd4fb2bc6c6c781ecde2dc4",
    "scripts/paper_grasping/smoke.py": "21ca752c2417202137fcefa0448cfa4c79ce3b12b9acb8ae914e97e0fc5645bc",
    "scripts/paper_grasping/train.py": "d5399b5c194b406f81bf64a18a1c1000044e96563860cea7fccef9a8e6958cdf",
    "scripts/paper_grasping/train_occlusion_predictor.py": "3ae240696fe44c5ea158a1dd78699e8b86cdbdcd4bd713560cf575a6d1f6f368"
}


BEFORE_VTP_CONCAT = {**AFTER_VTT, SELF_PATH: "ee91a1ad2ab2d4259814d2e29add46fa9f8fc863ac7697d85f54a18e328a6ae3"}
AFTER_VTP_CONCAT = {
    "source/tacex_tasks/tacex_tasks/paper_grasping/__init__.py": "8e97818a6c8d11a92afc6907f75b724cd2e4c8fcff56eabed24018abfd40b8c0",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/__init__.py": "136bbb4cdfaf2127b7501bb6d918dd4bb347bf1be40ba05de3470458d92c7861",
    "source/tacex_tasks/tacex_tasks/paper_grasping/artifacts.py": "f5d30d846d9b3c7e5fe169bec22ff0ad277dd9d4fd8d542849e25c07608d5251",
    "source/tacex_tasks/tacex_tasks/paper_grasping/bbox.py": "70dc4236ddc5b77411fb0a7360f4714e01489f34061b6c92e8273bbd16b16075",
    "source/tacex_tasks/tacex_tasks/paper_grasping/control.py": "2e6cd68e0733308cee569919dcff517ebff272aa950f2db2e9207b9354a5db3e",
    "source/tacex_tasks/tacex_tasks/paper_grasping/encoders.py": "6074ecde99b6ad7277e5043340518ae78cd5e0e52ae7b9e3fcce43edcac0050c",
    "source/tacex_tasks/tacex_tasks/paper_grasping/env.py": "7048eb04248cc03cdbc6f86f21a36007ec2d2f8cdfcfbfcef45f426503e589ed",
    "source/tacex_tasks/tacex_tasks/paper_grasping/evaluation.py": "788b386b9b6d2671408dd6f43ad477ac344c52e051d75fffc93c6aca02dae529",
    "source/tacex_tasks/tacex_tasks/paper_grasping/fusion.py": "a12a59ee1961e6df54f80ea2e719ea8c453ba8488b24926810c38f37de4d5f52",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/__init__.py": "6ed13398219afc9e8ac72ae947d2ea516cc6e0b793389b99f2b331797f8a0d5b",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/__init__.py": "28eeb51b80eef72815477f7c736ac465d38546fa3ccca539e1083837a46ad0c3",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/actor.py": "1cc6df31747cdbaa4b5f5ca0f8dfec8b049b407a94769df16a505efdf514d5c2",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/agents/__init__.py": "bfa9bed2755a01727974aea4b98abeb7600ccee81e242f3e0e9f58084cf02582",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/config.py": "b16b46b29182abea5050a4839d7b4849ec0cfaaca5f8cd5de9ee482eebe4ffc7",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/observations.py": "416af64329f86efc2d4837afe2275f0f071229ce3a3e6899e3ae0b0d3a07eefa",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/registration.py": "b095ee8539414d275e75cd09624b9be0f6210a78c4b623f76bdfb156e90b8a48",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/__init__.py": "87861cf157188698dca8a7fda29b1d7b9272d3b9b2152b006713b1eb80f89dab",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/actor.py": "19e4e6bca12ba3f9b7c38fe5c0ecfd48eaaa3f9af671052ce983651ac3b7e4eb",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/agents/__init__.py": "5e2f6878853d93899252dfca3dd83d50099393023b6a3fad06fba9fe3946e1c7",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/config.py": "1388592c19bbf1ea4c514f62346cfcf56222aea346b4ea26d1852cb600807a3f",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/observations.py": "0a5f5fb33619c521089780f5bf8e5271cec7edeaef9e3c04088ff4866412a484",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/registration.py": "bbe3b4fe551adc1ea26726ce7c91d2d3016f6926397b7d93a717260a3341bad3",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_concat/__init__.py": "d9df466b6eebe36ca50422e73ad5103aa1a594042d89c37efab6d593a7669fb2",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_concat/actor.py": "ab4128bf9b79f63b0a472349a407a08d4c41384be7ad170541039c37d8bbfbe7",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_concat/agents/__init__.py": "748d8dd255df447426791cbd6b2b3d607d2322de26eb7b34bb6c8a65363de81a",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_concat/config.py": "5e09a01ec75cabcc76ba816a8842e28175fc5b3fcc98f6624e453fd735f8c353",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_concat/observations.py": "cd7a701bb2edcec5e2e9a44735f2d4eeb6b7bc988d28b1370f6d1f80f3f15f6f",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_concat/registration.py": "af9974e0b9d675264d1e0b2b2b7baef125ecf1808eebef7a831c166ba6d2ca70",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt/__init__.py": "7a45ab3d9b8873a3e3e6ac97325399cbbe09f898c31a311f9a92a8a43edd2e8e",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt/actor.py": "ca0bfd5fb509c452d9784ed5a70c50d3710a17aa997143adb7b414dab02c7217",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt/agents/__init__.py": "997f20c0d97721288f40bf81c39af0bc34e4442391b823e9b1c8c840c9f5c5ff",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt/auxiliary.py": "1b3559f90f77bd95ce62178d804cbe67b46fe9b5a736be535f81bc76235d695e",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt/config.py": "cd011289299cc24c3eea98f993f0658d6ca1c2d5c5396bc525bc7acfb1cebf2a",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt/observations.py": "50f68a2423459fb3a30bff1e9e399081f2f2763fc57b81526d4f3839b61f8224",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt/registration.py": "3c03c6d6991c179248cc4642e497856a7d8e53bce24969c56555af6ca298a062",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt/transformer.py": "664961ca9d9eed2548cb9d0b1619eaff71c7fd8589f6c99c5fab509744a5886c",
    "source/tacex_tasks/tacex_tasks/paper_grasping/models.py": "57f78dea5e697e371df8769b886bf602c4ddc05f50ac9dece29bc953a27079bb",
    "source/tacex_tasks/tacex_tasks/paper_grasping/occlusion.py": "56c686700785736f06744a892c8594bb4fae6e1dd02880c04e2afae4ec681981",
    "source/tacex_tasks/tacex_tasks/paper_grasping/ppo.py": "4e2df380917a902b1147356b51d7eab455ce42f9ec6d7745e197261afe335bf3",
    "source/tacex_tasks/tacex_tasks/paper_grasping/protocol.py": "40c6e2330af952c479e1ad0d10b552017d2ec3c44fd34bb6400a55196d521ff0",
    "source/tacex_tasks/tacex_tasks/paper_grasping/runtime.py": "858cfb4149402822269d40f77a2b4c710e70b866843580621fa0e1185e4d6174",
    "source/tacex_tasks/tacex_tasks/paper_grasping/scene.py": "8bf6e03441c9fa21999c9f8f0244926aab1681807ad92ce6625424bd61a4d5af",
    "source/tacex_tasks/tacex_tasks/paper_grasping/state.py": "4ad17308705ab48a34041c18457fbdce2be78a883cde73e40a5a9a246844991d",
    "source/tacex_tasks/tacex_tasks/paper_grasping/trajectory.py": "aa214f7cc802beb151dcec1207bfb3c2d4c6fe7e947421ca839a1b1f68984257",
    "source/tacex_tasks/tacex_tasks/paper_grasping/trajectory_analysis.py": "ebeb3dbce66e1c62e2a9cb6cfc9e1f199260dd7a0c60f9e56c6d9004bd44c272",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_p.yaml": "ec58d441ef5832fc63ac2e99bf5d16ffd2bd2082cfc2ac5977d1bdba912e947e",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_tp.yaml": "0787ce520844d9e80aa9d1ac75e32902e9b66d0ad76cf031447c3035c14916eb",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vp.yaml": "9156ebfcc677620ef9f8651e58a488f00362fe0304a1f90f1a5ca4468f42f72c",
    "source/tacex_tasks/tacex_tasks/paper_grasping/agents/ppo_vtp.yaml": "58f36b21b11baaa0f0321a1110ef69e8037fd7572075b1c7352ddded7e0328a7",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/agents/ppo.yaml": "9fc41a19abdefe93a035f505c8b29526b7b9cdcbc3354b42143e610d5938560d",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/agents/ppo.yaml": "a5a094c6bccc1077918326ee933e31085b8f3d5182df91953d76357a0f004fb3",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_concat/agents/ppo.yaml": "b4c7e04ec51b3aa8a5454c46c1e42e871e973699d4f0a3620856ebd3b18170ea",
    "source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt/agents/ppo.yaml": "645e3b35e2fbc2672a69edd7ce8a26d12ddc66e5b86889939b4be996b9576e2b",
    "scripts/paper_grasping/_bootstrap.py": "a468a2271762af30716f0f4c72bc86ce80ce4948ff1d7774452f3401346dd08d",
    "scripts/paper_grasping/analyze_trajectories.py": "984c8236a2a039b049bee26994e0c44e5d303426ea3f3d1489ceede4ee21a73a",
    "scripts/paper_grasping/evaluate_800.py": "6a70f18883626c86f4e271d543e676a68841f3668d65003cf28f7cd1fd2fc427",
    "scripts/paper_grasping/evaluate_grid.py": "7494638ee99507ce39e169a3ff8bc6b55d1ac9e96fecbb955a1c463c030b2451",
    "scripts/paper_grasping/prepare_occlusion.py": "3308fb19b368c3676200875fe49debf7d95a30768dd4fb2bc6c6c781ecde2dc4",
    "scripts/paper_grasping/smoke.py": "21ca752c2417202137fcefa0448cfa4c79ce3b12b9acb8ae914e97e0fc5645bc",
    "scripts/paper_grasping/train.py": "d5399b5c194b406f81bf64a18a1c1000044e96563860cea7fccef9a8e6958cdf",
    "scripts/paper_grasping/train_occlusion_predictor.py": "3ae240696fe44c5ea158a1dd78699e8b86cdbdcd4bd713560cf575a6d1f6f368"
}


# Passive Actor-output diagnostics; no learned computation or protocol changes.
BEFORE_ALPHA_RECORDING = {**AFTER_VTP_CONCAT, SELF_PATH: 'f6b0c59c63e665910f942c901fbe2d5165702823d3cc307aa02ce804b046202f'}
AFTER_ALPHA_RECORDING = {
    **AFTER_VTP_CONCAT,
    'source/tacex_tasks/tacex_tasks/paper_grasping/alpha_recording.py': 'b23d15ab9fe58534fb5f6de49bdfc170776d1800965e0afac3590cb7170f67fe',
    'scripts/paper_grasping/evaluate_800.py': '05a10bcae56997d8f24b03eb278e3d0e23ce69dcdb4c7f6204c2b3e57e6d9109',
}


# Historical plain-VT architecture registered as a new, task-isolated method.
BEFORE_VT_LEGACY = {**AFTER_ALPHA_RECORDING, SELF_PATH: 'f92f759bbebc53fb4aefe32df236e7f7e06c4717bbdbfac4cc33bc762158b135'}
AFTER_VT_LEGACY = {
    **AFTER_ALPHA_RECORDING,
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/__init__.py': '2220e0ecd12891a594dc277ce5bf613f28255e3cb099bf8d929a2d0ce8c7b403',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vt_legacy/__init__.py': 'f962f37f020e30a51415e19dc3cd0df86680140dbc9d640d192e9593c44493ec',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vt_legacy/actor.py': 'c4e52cffca7b35edeb0c25b4bc02e300da048615921c3cec8d0707f29c33791c',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vt_legacy/agents/__init__.py': '77ab852d2750158b07d17e2f20a097c0f9d2fceb9378991e024ff54998c5ea78',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vt_legacy/agents/ppo.yaml': '39f738a7b69d076e2323360fb4c3bb2700c00aa1ca791d9e0c70a0b65087e2a0',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vt_legacy/config.py': '1dbff37a71577f16ee1f8e1266dada0b1d46ad6b2db101fd7019059090a5ad93',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vt_legacy/observations.py': 'd618023de45c36938eddd6ded41e4430ec2e97b6516c130c0a59c6c3a6e7d1a1',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vt_legacy/registration.py': '10b4598badb90b96dd849fa4c49995b6600765bbecc2db727d7a7f944dc9a26f',
}


# Two new task-isolated reliability methods; old diagnostics retain their schema.
BEFORE_RELIABILITY = {**AFTER_VT_LEGACY, SELF_PATH: 'af5db8692afe6b76e838aa1ac97b654479cf42d758d1981f196b24cf85403c83'}
AFTER_RELIABILITY = {
    **AFTER_VT_LEGACY,
    'scripts/paper_grasping/evaluate_800.py': 'c882ac25bc7ca4201a68783cf1332a0632bba6050f5866e0e256a857ab57dbab',
    'source/tacex_tasks/tacex_tasks/paper_grasping/alpha_recording.py': '66371737e4f47759a98728bd8c594c4de618c58358340a749fbfb1405872021f',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/__init__.py': '5f8d535253ec9a3ef568c3d885c7c92831c14fd496fa0c45f81b0fa4350fb216',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/reliability_cross/__init__.py': 'e2961fd523e37d1285cd2aea45063e2ded4a6021e39cbf8c415b3246190aa7df',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/reliability_cross/actor.py': '8575cf1e71a734cb7ab4d3db92cefffeb9d46fbbde7bb611ee2783952c68ca9d',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/reliability_cross/agents/__init__.py': '8cf6d8d352b2bbc00d6ca70ffae9a2566aa290ae9757f9c10ada1963ccfc3d69',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/reliability_cross/agents/ppo.yaml': 'dd75c302e957de4bc9cb7be93828d39efe14b852a35c860eb677e6498dd1fff3',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/reliability_cross/config.py': '6babbf7bbdd715d959d93fd9ed90bb6f624c67e5e324ba6b85c96b62e1031f08',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/reliability_cross/registration.py': '67dcd01ca2173be0fc154912ad10a0b043e5fdc8f0079e8551911c0c6fea45d5',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/reliability_gate/__init__.py': 'f9b82f77eb606880b256a608092ffd58bbf75a9092f1547684d5b7179ff47416',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/reliability_gate/actor.py': 'a9888d92c0347e453e57c92d77326671a89300676e7bf5756e9d7417b2630c35',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/reliability_gate/agents/__init__.py': '3131f8650b321212f32a96824a22097ac2c7dc51e5b7b122f52c8266976fa302',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/reliability_gate/agents/ppo.yaml': 'd290ccf3d970316c2aec1290cea1c620a24f2cee105263ec4172d0942b502ecb',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/reliability_gate/config.py': 'e04addd68c8967b03bcfe327dfde8ce85276dc42f9e573f1f1f534af49cc2a01',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/reliability_gate/observations.py': '5574050cd3a61e4ab0a334177fc82a0a3fa410b0a2c8a6821f07bf9e322288c6',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/reliability_gate/registration.py': '4fb3341b1c36f6cc1d7c94974496ca69e4682811e73125c0ce0f6b5c068823db',
}


# Task-isolated Q/K-normalized GelFusion and optional loss-independent diagnostics.
BEFORE_GELFUSION_QKNORM = {**AFTER_RELIABILITY, SELF_PATH: '98b5d43b87b12a47d8937dd11f49ab37fbbe2624c17f55bad3e4a912fcec3984'}
AFTER_GELFUSION_QKNORM = {
    **AFTER_RELIABILITY,
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/__init__.py': 'f575d852c8ea8fa956f7f0907cdfb6b812e2dc217a6bb337608b515904baf55f',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion_qknorm/__init__.py': '95a835f2357b293c94b198e29703d37d3f30dae2a78a50db9fc0a9551d95f479',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion_qknorm/actor.py': 'dfd40d989741fed18ef7ab4c70359b94c37396cab52cad155bf3f61e6a416e0e',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion_qknorm/agents/__init__.py': 'bb38fdbcda6e40ac82891dcc20ed24891db5c10c604bbc062f4964710874a002',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion_qknorm/agents/ppo.yaml': 'dee52a575f699526bbe5bea86d03484db0838d875546c898d3da95f19e3edf48',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion_qknorm/config.py': 'bd96b70bfaf058f491a609e2d0bcf46077ab7c03de7d5a323359f8ef109da8db',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion_qknorm/registration.py': '419ec4e7d9ba4fa0750598cfb35f33e607e29e142e5d0517372dff64368d7029',
    'source/tacex_tasks/tacex_tasks/paper_grasping/ppo.py': 'd79dc8a3175d05970e862a9d72dddb1b43775ee3e363f356442f841d1f2af638',
}


BEFORE_VTT_QKNORM = {**AFTER_GELFUSION_QKNORM, SELF_PATH: '79b2f0fee805a6f2363d9127dd5aa9805980aaad5bdd182de5e27469338af2d1'}
AFTER_VTT_QKNORM = {
    **AFTER_GELFUSION_QKNORM,
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/__init__.py': '08ba1ea9a459c280042d78da1ca66c91e7a3d3dbe3276bae369545db25289bf7',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt/actor.py': '42d46be6d142f1ac314ead2b0da502eb6d8ec35d7d5de6c3d7a40ec115090ee8',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt/registration.py': 'd7eb646f321739c632791e289d7ae65daf1c2e6cbe7a20f14cc403a678b8cbf3',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt/transformer.py': '378f988aad83ef6d6e74e82e58eda0c3dea83bedb499a5c8ed951d47d6ce652e',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt_qknorm/__init__.py': 'b82742bd36ebd417c53477b79c68ae5214d2af4e171aafa3883a5c3cd1b89166',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt_qknorm/actor.py': 'e69929aac3b91b250596022218bd180870cb0b2ccc5ecb478a4474672b4830b2',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt_qknorm/config.py': 'dce8233eac15be9a2df13c0e4ac09bd7063f444c3fdcf6a1727b8831efb8e883',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt_qknorm/registration.py': 'c3ede1087c193f17048d58305ef1284508c8f4023631456d203e450230ffd624',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt_qknorm/agents/__init__.py': 'ee813a27c95cd9e6ead37770bd1dd37bff3a3868e995d6ac2cfd728cc1d97eed',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt_qknorm/agents/ppo.yaml': '6fc4333a3b53ee6479fb1bf16649343be6026bb432c2522a42943bb4b56bb9d6',
}


BEFORE_VTT_QKNORM_DIM256 = {**AFTER_VTT_QKNORM, SELF_PATH: 'b764e1c7fdd06230529b4454f187bdc6baa04a6387096641309b98a3df76e48c'}
AFTER_VTT_QKNORM_DIM256 = {
    **AFTER_VTT_QKNORM,
    'scripts/paper_grasping/train.py': '7c4c63115e38269a8b6de82fbd5cc3fe6ecd27f57d4a597e9e0c482a45081838',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/__init__.py': 'e526e61aaff3f7c85c1aa6aaba049a4d2dd1c6ec0d48e5833f90b5e3e8438ab7',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt/actor.py': '8b3c098a898957a7cb9c6253f570966a8773510abf476fffd77588b5eabad194',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt/transformer.py': 'a8c46b72c3fc48d20bca18259824c02cb0d24ca46a9bd4a32f17e4a89afcb476',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt_qknorm/actor.py': '5740ad0e455f2eec1ba972ba757c5b485cbfbf65a198aca594f02012a50bfbaa',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt_qknorm/config_dim256.py': '0af3c1b3f8ad7de6028e1f550766be4e70630b43057019ecdb539bdfeaf1f0ea',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt_qknorm/registration.py': '666870af0ceb1bc557ea162acdcf4fe521cd6aa0f6230fab64b7c23135e6cdca',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt_qknorm/agents/ppo_dim256.yaml': '256d171ccd34993780e81f8ea58fb3727e066d991a0729897d79dea13e170d13',
}


BEFORE_VISUOTACTILE_NO_GATE = {**AFTER_VTT_QKNORM_DIM256, SELF_PATH: 'f344f2f04a854f8bc70fa6bf990ba8664b125fdab7246bf9956abd2dcda638f7'}
AFTER_VISUOTACTILE_NO_GATE = {
    **AFTER_VTT_QKNORM_DIM256,
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/__init__.py': 'aa3f38706ad832d5b9c504e8a81ad6d4f3da069819e691d8c644380c17b96429',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/actor.py': '24e91d73d67a08106077ba1f9a4eefbbec725b2f82d6c296435d8b7e0f8553b7',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/registration.py': 'c314457e3aa4dbb588b0a5e89369915d55376e1c3918b918d26ec0e6d92579c9',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/config_nogate.py': 'c02f40bdb2af625bd8bdfcf27019ab6cc1c0c64a8d61bc3e593b171063913a9a',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/agents/ppo_nogate.yaml': 'd88b92e684aa3e862b2a35b9e0dcd630d93ba8af1c5553c33dc9e118194f4c14',
}


# ReTac fusion adds only independent tasks, features and PPO actor configuration.
BEFORE_RETAC = {**AFTER_VISUOTACTILE_NO_GATE, SELF_PATH: '5dc7597bb0cd87aef031e4b3831f36b9f05646a5b8455fa4486cf08f9f66933d'}
AFTER_RETAC = {
    **AFTER_VISUOTACTILE_NO_GATE,
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/__init__.py': 'e92a416b2440307949a3626917c730463eb2f76ae4a7551fd255b70a7b0f3b2b',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/retac/__init__.py': '792fff9bcf7d4fc0d41281563f77be0733021db581e153ceb3672e7e157eabeb',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/retac/actor.py': '08c51490d792ab2a6b4273f258d6e3eed2ad7ebc2f22408077fed3e9c6e8e4de',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/retac/agents/__init__.py': '84af146c9c89fc48acb41f5e37c57a8b1b7f487aaa3710a0ce392acf941b8a30',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/retac/agents/ppo.yaml': '16bfc1b622d7b7fd6569784e0000d2b14dbca08dc9aafaf0a80a7ffed43a3ed9',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/retac/config.py': '9eeabe79213a4f7c77045d3db92a518b0213040450a0c4dbd0ab61e8c3bb82ab',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/retac/fusion.py': '389fe01a7a8d3f0387730671316fbe4056cbb25896ffaab6282a748951d97c75',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/retac/observations.py': '399a4499b5fd714dddb7ace8d3a335867420abc6d1ead432f1d74154c167483a',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/retac/registration.py': 'eef9d8496fb984ed4c6718b6879e19972c07aeb1c291863578b2cd07f5aa4b01',
}


# Independent per-sensor histories share the original NoGate observations and scene.
BEFORE_PER_SENSOR_3FRAME = {**AFTER_RETAC, SELF_PATH: 'a5db449175faf09d04189969db3e16273bafc819f89b89a4770493e6effe4741'}
AFTER_PER_SENSOR_3FRAME = {
    **AFTER_RETAC,
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/__init__.py': 'ec5caa237e20421a0fcd89c209ae8bd4e558acc5f8cc79d90665c02890ed687d',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_per_sensor_3frame/__init__.py': 'a8b3ce49610d9a0afe082a9bdc20c870ce01d3c918c2d7d65ad9c0ce87442d9f',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_per_sensor_3frame/actor.py': '3b2c3999576691f967f1c7d213cd60d31000914a8b997f060001165c0a978d5c',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_per_sensor_3frame/agents/__init__.py': 'a964f9bba7b809baab4d5f8adc3c26c9e0a8548eca4a58fecd6e2650308904c5',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_per_sensor_3frame/agents/ppo.yaml': '8f0827f81df55230a8b82b9b07c8474d826bbf4dc353a093d36f5cf5ecb9d060',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_per_sensor_3frame/config.py': 'd21a708fe8d2b917026e5c4c9953417c21090a8f26f63005286dec60a9defa35',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_per_sensor_3frame/registration.py': 'f024cf0a905dc3d3d07f1fbb162de9f10b9f98bdc432c097e21904d5b486a94e',
}


# Single-frame grouped tactile attention adds one task without changing old paths.
BEFORE_GROUPED_TACTILE_GATE = {**AFTER_PER_SENSOR_3FRAME, SELF_PATH: '5226bf11dcf9fd9097109895f45e1676c0a14eb93994b18bbd22e0acbe5794d2'}
AFTER_GROUPED_TACTILE_GATE = {
    **AFTER_PER_SENSOR_3FRAME,
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/__init__.py': '78463d6e35e8740a6a2e6417ef1bd16b27a2604d2179d4f529dbe521a31c9d25',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/grouped_tactile_gate/__init__.py': 'ced123142964fb2e9b357516824731f811034363a0286f5e51251c92d30385b8',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/grouped_tactile_gate/actor.py': 'a488f6f7a8493c14ffb474e25e21328554e084ae099c50673922415360f58fc5',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/grouped_tactile_gate/agents/__init__.py': '0c7cdb3d93a202f1e2869836e893418d0ca1ab453e823c6417663a906782ff2f',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/grouped_tactile_gate/agents/ppo.yaml': 'a8a84e8ec1f5931493988e7c5b1308cf47e1c51c01140721d3aad163271aac26',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/grouped_tactile_gate/config.py': '97997903964e2af80e7371182a9032d15cde9bde44141596b9f519f1e6efb81e',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/grouped_tactile_gate/observations.py': '29a7b73c1b4c27f47b106b3f379b457e0edceaedf43a9d82feca0cf1f187912a',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/grouped_tactile_gate/registration.py': '1b7a4189ab158327cbd721af990cc6c08f8ad0c4f320c765743dffc467fd6953',
}


# Parallel continuous-position inspection; original grid evaluation is unchanged.
BEFORE_RANDOM_PLAY = {**AFTER_GROUPED_TACTILE_GATE, SELF_PATH: 'ce6fa4d5503af795fedbb46e081b70f98bcc1610abc0b3af2fd6b44cd8ae1df3'}
AFTER_RANDOM_PLAY = {
    **AFTER_GROUPED_TACTILE_GATE,
    'scripts/paper_grasping/play_random.py': '7cd5ce6fb82df1b6bfeb6666feb1f944db8c91dabfe34f27c9fc7a89a7d7c99d',
}


# Independent privileged-state control reference; original P remains proprio-only.
BEFORE_PRIVILEGED_STATE = {**AFTER_RANDOM_PLAY, SELF_PATH: '1585c0a7b9794f747620f715f0b6cface01484c4bc09d6fca165552414d8d504'}
AFTER_PRIVILEGED_STATE = {
    **AFTER_RANDOM_PLAY,
    'source/tacex_tasks/tacex_tasks/paper_grasping/env.py': 'a35c116318c54a8b10666fd1f0761065dcca8cab2230ef7205baade58d5ac220',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/__init__.py': 'fd40b7d89cdac3e5acf6d96d2c4276ac860b718deb9a8c1dbbdb684403100141',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/privileged_state/__init__.py': '5c3b0c8de650551351a2d1c5f948c63d9e4d12dd1ec3560eaaca2baa0535c4b2',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/privileged_state/actor.py': '630efa6d7ae1e91263acf6d2bd4d0523071fd7c18e5647e82ad04a97968efc19',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/privileged_state/agents/__init__.py': 'd2a4f1585fca4f98d42090ece3a6fd1594aae9017541545a2c86f1dfaea08818',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/privileged_state/agents/ppo.yaml': '8682da5bf989317027c12424f3a95238a4e1955a5e151793ce4fa5e210deaa03',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/privileged_state/config.py': '9b25ac210b6b06dee2109dd1890cfe7ad3d7e57a907462aaeceeb0c587a420fa',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/privileged_state/registration.py': '1e5ab2f714954eefbe69340189566262a1da8f520e1497d057a38b504e654410',
}


# Original VTP sum/no-GRU ablations; no original task or checkpoint changes.
BEFORE_VTP_ABLATIONS = {**AFTER_PRIVILEGED_STATE, SELF_PATH: 'fd5cff20ed9723e45c546c3f81a52a79863ae806fb75f46def0a419d045761a8'}
AFTER_VTP_ABLATIONS = {
    **AFTER_PRIVILEGED_STATE,
    'source/tacex_tasks/tacex_tasks/paper_grasping/env.py': 'fe00f10c20e9496adde785c4416fb7b92d9560161a0fbf61f6e8bd17833251dc',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/__init__.py': 'ece2db4694ea45b4647452794b46322788d7c872149f5f68a3f667460f3ce2ff',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_noalpha/__init__.py': '8ad3924a8b6dfef0a94d36af017445447d80f7c7d9d5a57a504f2211423630e6',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_noalpha/actor.py': 'a32157315afde17bdbe7720767c4279ab59b260dd7a866409f2eddf978920fe8',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_noalpha/agents/__init__.py': '40950505ec4b69dc65bc2f795c6aa1c823b47e073e6f23176ab0f340a0c8a90b',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_noalpha/agents/ppo.yaml': 'a31c2d6c08a6199422756de501815c2b07fb25bd814d104abefd9ca5f6834355',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_noalpha/config.py': '2dd9d72aff4e86ffc6ad2194dfcbadccea4b94b07d72d9b75514056d1af6cf3e',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_noalpha/registration.py': '2cf341e37adcf866d937a3e10af63cb8d7d2f7f90968d88c55e5c2b4419befe8',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_nogru/__init__.py': '2dcf65398e6593bf4a1c96b3b844d08dd2ccdd6e09f19dcd0d1b25bfec1f72c3',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_nogru/actor.py': 'f28b8422cd5ef09b0303a6cf82b6644e485ec629ac2c23bbff87046bd3321506',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_nogru/agents/__init__.py': '87d0fb01bcf3cc67955d9c0269ceccaadbbaf5f9833154f7306b343644146f20',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_nogru/agents/ppo.yaml': '2154a41f49e03a0355ecc3d1711dad76647fae709cd1763d625bb57f9343e19d',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_nogru/config.py': 'f093bdaeea28133040477634517afc69a21099e7a1c3ad2b30c55c5698e9686e',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_nogru/registration.py': 'dcc7293e6860d742b1042815338028b297a6c3431b878d7b8f661f3d94deefa9',
}


# Opt-in evaluation caches; prior identities did not track the tactile backend.
BEFORE_EVALUATION_PERFORMANCE = {**AFTER_VTP_ABLATIONS, SELF_PATH: 'd88f7d6ad8992cbc48eb8cf600f9053a60e65d32eaed042e8f6c4fd20751d464'}
AFTER_EVALUATION_PERFORMANCE = {
    **AFTER_VTP_ABLATIONS,
    'source/tacex_tasks/tacex_tasks/paper_grasping/artifacts.py': '02861677e3f451c0d028efd4092e4622fbb06952faab805afc5c6b120e5c0b36',
    'source/tacex_tasks/tacex_tasks/paper_grasping/env.py': '1a9f62bb7b09662776aa022071a3b8785e2adc2b99097902ef5e5b1af2339470',
    'source/tacex_tasks/tacex_tasks/paper_grasping/evaluation_performance.py': 'cadc7c493aeb0f7e32f0ee783f9e3f6919acfe4e994aa5ba12697318f7f31a2c',
    'scripts/paper_grasping/evaluate_800.py': 'e20e8ebfc0629cc709219acd3a751ac774e269629c35589c8ce8f948925311b8',
    'source/tacex/tacex/gelsight_sensor.py': 'e5c9c67791e43e7821105a9960b50a52ad43eb8363d7f369bff4897500946a63',
    'source/tacex/tacex/simulation_approaches/gpu_taxim/taxim_sim.py': '1e288210e8549fc8b0deb23ebe7977d8697e8d057e4c3d1ebb94d4b2d6ef7ee2',
    'source/tacex/tacex/simulation_approaches/gpu_taxim/sim/taxim_torch.py': '8913f098617d3d15182353a658ad6b306962cd9bc7e82e105e76d3de5b9ee659',
}


# Weighted branch concatenation is opt-in; existing actors and protocols are unchanged.
BEFORE_VTP_WEIGHTED_CONCAT = {**AFTER_EVALUATION_PERFORMANCE, SELF_PATH: '7dd1dcb2700e85d97832eef00392e9fd094c80fa5bd974c4ae80963a3b44b76e'}
AFTER_VTP_WEIGHTED_CONCAT = {
    **AFTER_EVALUATION_PERFORMANCE,
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/__init__.py': '467804ed84adec0df2c9c2d8f69554cc89acff8d03f0856d1b34326825bb99cb',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_weighted_concat/__init__.py': 'd9c704e347c94711f4fb4d53a3bd98883477927231548f326e14598c0bc6bc23',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_weighted_concat/actor.py': '21daed7d390926d0a55f7865c6d02beda7ecc623624aadd13669682fb9b71bf3',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_weighted_concat/agents/__init__.py': '6b54cdadeeea1ecae32a8daa34b455c86b2c15bd8f3346c99dcc461015f06501',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_weighted_concat/agents/ppo.yaml': '7cf1fad06c489ada1a42d2606992386e10838566ede34b172ddc064a44324e4f',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_weighted_concat/config.py': 'bf887800ec95416da833c76dc22fbcbd3316bb638fb3a4459dd8a26f34e49ed8',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_weighted_concat/registration.py': '3fa112b0ccb5d81a46a3417edfba23ee3921a726df0cf5a6528b5cfc366336f8',
}


# Extend Cuboid-only methods to Cube/Cylinder, preserving all existing contracts.
BEFORE_MULTI_OBJECT_REGISTRATION = {**AFTER_VTP_WEIGHTED_CONCAT, SELF_PATH: '39aee95ce58079ea57836e022a34df0d80211541cea69588ad240111e571a256'}
AFTER_MULTI_OBJECT_REGISTRATION = {
    **AFTER_VTP_WEIGHTED_CONCAT,
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/grouped_tactile_gate/config.py': '58e461090515d5b3149aeb7b13961cea319f922663ca836858d2bc81c702233c',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/grouped_tactile_gate/registration.py': '57f680027ff3e5a6606621da9104b4fa75a51ded7a738fbc7746f31b6fb276ef',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/privileged_state/config.py': 'dcfc39dd07667f433909662db47663a9837e07022746991c5b531e005b66721f',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/privileged_state/registration.py': '8b1cdd29bd2dba8f4eb754436b53613916ca01e49d3e16d632dcc932dc85d347',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/config_nogate.py': '950426ede5f38aa39130dcf4e2d42682de00e3dba7f3aa238b7df4cad50b626f',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/registration.py': 'f9b23e2f259cc22cbc9050b47a547d3f44326f5f70dec27efeda1bd572e03075',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_noalpha/config.py': 'c481129f49085f22191beafc245e00c25f7a36819c4cb2d38361430bfe9ffd56',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_noalpha/registration.py': 'b254d37c9d55a85c2d5c5d6d86a79698c18ed66601f132d076c2a411e1096a4e',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_nogru/config.py': '8513896620e3735795a0dbb2c164ec5f00a52598f0b6eb0cbc6dadceec42eca0',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_nogru/registration.py': 'e441842b52a9614c7c57b48e07744f2fe0f6732ba5d15b98028502d9c3576842',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_per_sensor_3frame/config.py': '51522064b3680ed43754f77a83221a3c2fba836485b167ff0a465f97e81d613e',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_per_sensor_3frame/registration.py': '43ad6bc147ae70ab7b95555a7bf4b60a9b1ee4a7aa8db87da52f5ed037dc12ab',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_weighted_concat/config.py': 'a3639cb56399279b03a9600ae07a298514b80f59293ac19f341cc5ff94181a7d',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_weighted_concat/registration.py': 'c682a0f335258f50c7e657a568ee6068430d31b70960059364603f0a622c3bf2',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt_qknorm/config.py': 'b8b8d71ff21e85a2c0b451a5633bd05f09af4db838d71a7066dd295f8ec8fe81',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt_qknorm/registration.py': '34659780993615d577d64a35a2417136f263b6ddbadf7514dbc0af89df994351',
}


# NoGRU was saved on 2026-11-30 while the opt-in evaluation instrumentation
# was being completed. All four historical files were reconstructed from the
# recorded patches and matched the manifest SHA256 exactly. See the offline
# source-audit fixture: training never enables these caches/timers, and no
# actor, PPO, physics, reward, observation or done definition changed.
DURING_EVALUATION_PERFORMANCE = {
    **AFTER_EVALUATION_PERFORMANCE,
    SELF_PATH: 'fd58bcced07e8261d05802ae23c6de14ccfa23766630e62bcf1c8f2ae4e23286',
    'scripts/paper_grasping/evaluate_800.py': '603af67ad7433b9390b92d943fb2a4dcc6fcdde6235d774753c572411b240ecc',
    'source/tacex/tacex/simulation_approaches/gpu_taxim/sim/taxim_torch.py': '2c6347fd7f6edb6f716a84cd258a277c99f1a93a94aefae1c663ced4bd070b3b',
    'source/tacex_tasks/tacex_tasks/paper_grasping/env.py': '0e48551bd70ab058f65b640bd0a57385483334e1169a5a5c7de0882b05b7094b',
    'source/tacex_tasks/tacex_tasks/paper_grasping/evaluation_performance.py': 'ba7e4455cf05d5c505e03cd302f4889b79b5f43fa53eb01100645e9d8ac53c25',
}

# Preserve manifests saved with the complete three-object registry before this fix.
BEFORE_NOGRU_SOURCE_FIX = {**AFTER_MULTI_OBJECT_REGISTRATION, SELF_PATH: '1fa3ad36a5f7273df59f669cfe2124200c00a5447581ecf035f3ab31ef896df6'}


# Independent visual/visuotactile weighted concatenation; old methods stay unchanged.
BEFORE_VTP_VISUAL_WEIGHTED_CONCAT = {**AFTER_MULTI_OBJECT_REGISTRATION, SELF_PATH: '4294921940730c5feff97755f8343a53eb8a688904a3afa4a6a21f786886e917'}
AFTER_VTP_VISUAL_WEIGHTED_CONCAT = {
    **AFTER_MULTI_OBJECT_REGISTRATION,
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/__init__.py': 'f6f7754f0c82100d7dce3fe128512440f62551bb548e38853bb3f9bdb293cb7c',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_visual_weighted_concat/__init__.py': '261fbc0aab346c01214c2600a140e667b6cb8d68c3e4ccb580631e12855c153e',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_visual_weighted_concat/actor.py': 'a2aac0afda8e75dffd134f9dc46ce0cd871666348f867e422466a91527d653e3',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_visual_weighted_concat/agents/__init__.py': '785c4d6d82d8a248163b71356e92525b5a7115970d0a95f86afe843171eb6449',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_visual_weighted_concat/config.py': 'a355ce60117cc407d2046930420cc788acb6fa63ebafb16f9313d52f1bfa9d22',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_visual_weighted_concat/registration.py': '30828362126ae8d68efd6dc5a50994c255d9f52cd7be64b06d203dfe61b67714',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_visual_weighted_concat/agents/ppo.yaml': 'b5de1e27f0a2576b3c2be0853ada07d098a188ff14132c5c0b3ec2d532bf0e56',
}


# Original weighted VTP mixture with an extra projected-vision branch.
BEFORE_VTP_VISION_CONCAT = {**AFTER_VTP_VISUAL_WEIGHTED_CONCAT, SELF_PATH: '4b724e5e88fce21b6a258140f5a7cb82cc9e9448510b1c724947a3062192ae87'}
AFTER_VTP_VISION_CONCAT = {
    **AFTER_VTP_VISUAL_WEIGHTED_CONCAT,
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/__init__.py': '778002ded4b623267ce85ef63c0cafe322ade79e723df0bdd07fd3d7a5b5e5b6',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_vision_concat/__init__.py': 'e457daf746b27b10e4db3828a0a7d9baad70482a3bdb449a3d4a6c88aec642dc',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_vision_concat/actor.py': 'c7f574b6d43758b5a63ac7880ecb0d07e14c0f68ad9bb2a6c8fbbd44ab650e93',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_vision_concat/agents/__init__.py': 'd41ae2a50dbd176d3cd00db55cff8edf0e31303f800dc798ae6105db6d48cdd3',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_vision_concat/config.py': '73c63cd3480b8f6085815a3ea5069cc2d632c8183214dc6c8647cdf1367f0ceb',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_vision_concat/registration.py': '8aca61dcfa57ae3a9c6546882a165c4566ec45a86edee78e984001c8017e6064',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_vision_concat/agents/ppo.yaml': 'd8b2bbdf871cb08c39e97eac001118c554c606869348f016ee4ba2ce1b851a45',
}


# Opt-in trainable-vision / XY auxiliary methods; preserve all older task paths.
BEFORE_VISUAL_POSITION_AUX = {**AFTER_VTP_VISION_CONCAT, SELF_PATH: '81a8cd02441a5c9729b4695ef009a17a75cf0d0c07a9efcc980bacd50a14bdcf'}
AFTER_VISUAL_POSITION_AUX = {
    **AFTER_VTP_VISION_CONCAT,
    'scripts/paper_grasping/evaluate_800.py': '2e56d0471a35e00a4b25bd2378f2cb4b6914d66522d0657dc7f072c602c993e6',
    'scripts/paper_grasping/smoke.py': '78996b93d5140d71960a787914ce341ebfed6e2738175b698030374918dc3a9f',
    'source/tacex_tasks/tacex_tasks/paper_grasping/env.py': 'eaa80217fcdea36cfbbecfc54e34bcae45f559c4bb5ea5b8a0bc37000441f8b0',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/__init__.py': '731ff935d73f4d3288d6868d3bc721bdb18f521901d74208a88d4577aeae2434',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_aux/__init__.py': '0e5a7f8c18f666e963b069f82f0de4dd856353ab4d60f51e71afae7387d8a822',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_aux/actor.py': '1c426bc441f397b4402895df090004d77a973b3f4b30663dd17483cb4a279649',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_aux/agents/__init__.py': 'c37a53d31e8fb71928a8cf2737b11b83977d273e20a17d632bef365ef459f8e4',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_aux/agents/ppo_vtp.yaml': 'ff019ed7fb620d4b261a507faf5269de40550a937fca0086aa2c57b52bec0997',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_aux/agents/ppo_weighted.yaml': '34ecbbddd607b5c099a75f1563be52174d4427bbbda48913fae1f149052e0210',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_aux/config.py': 'dbd73375f632598eba743d38d8141019d7501cfecbe7a28130ca22ec70d90ae0',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_aux/config_weighted.py': '9cd527d6780c4b535563446f086cdbd5d82b7dd6b517b42e70f575f21477b090',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_aux/observations.py': '6b0112ce9e51d10c794be0c02669a0e345a909660ac2f6de118cfcb0b7266a3a',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_aux/optimization.py': 'b15425d54516706de93115fa681b7b5f92c70bf40a48b2e2a3aac0c1eafc158b',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_aux/registration.py': 'd11dbf737fbf4f43293dd80207e079660c4aecac5ec78af454f25ff1b6892e14',
    'source/tacex_tasks/tacex_tasks/paper_grasping/runtime.py': 'a864603629d19c2354b9921a68bc07d7026eca3c019bfb84df904e3c54511ad6',
}


# Sample-weighted microbatch execution; old configurations use the original PPO path.
BEFORE_VISUAL_MEMORY_THROUGHPUT = {**AFTER_VISUAL_POSITION_AUX, SELF_PATH: '85681298551059aa0560e7a3629a1b01b13a01aea08a6b966a172ce89f45d9e6'}
AFTER_VISUAL_MEMORY_THROUGHPUT = {
    **AFTER_VISUAL_POSITION_AUX,
    'scripts/paper_grasping/train.py': '655ba59e54ee1ae22807a25e81235cc9268c99fd128ffc644b94bc7486117286',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_aux/agents/ppo_vtp_throughput.yaml': '34d50a83f7c53c77c807a77c58595f2061399a2eae92ce9d39e1b8d59b6e170e',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_aux/agents/ppo_weighted_throughput.yaml': '6542b5954341eb75cf5304f6cc0a38149616f837d15c9fdbd1665e99ae330d0c',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_aux/config.py': 'b1bf9720683629c622be7563dfdb061889e2cf6ccd3ede6ef6c4bca064858ac0',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_aux/config_weighted.py': '65a0078ad853707ca2cc5743d98d7f879a0ce5fcc73b056756782df4c8a99316',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_aux/memory_profiles.py': 'c52368bd8805ab2a36366f96b3ecff710aa36b09a20e9d0ae270316a473061e3',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_aux/microbatch_update.py': 'df58073ad762a29b283b1df650ca693a3ff2e48f1c467bd0bdb1f3a07af7dd0f',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_aux/optimization.py': '7022a0c56049614f5e0084b21033ec45e1cc92db4531ff37fc4e94503e6020d2',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_aux/registration.py': '3593cdb50773c38a6e5ded8b2ccfe1cf0a85fbfccc9d2be9c961347aab95753c',
    'source/tacex_tasks/tacex_tasks/paper_grasping/runtime.py': '4c7ff4b5fc71086460628db611b4e7f5359bb96c4d67c94382dd60af8404b03a',
}


BEFORE_VISUAL_SUPERVISED = {**AFTER_VISUAL_MEMORY_THROUGHPUT, SELF_PATH: 'efb8a494f51d777ef4d6b04b7b14b3c8c4e39e7746feeda1f32d86e0803fa5ab'}
AFTER_VISUAL_SUPERVISED = {
    **AFTER_VISUAL_MEMORY_THROUGHPUT,
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/__init__.py': '5e19905629aca02182578fc2e7983e89faad8dabf86d28825c34b3f9b0e749f7',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_supervised/__init__.py': '0befea1fb716f1fd2399df6eef324b4ae8a27eb0e598b55c0ee8a4985eb696e7',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_supervised/actor.py': 'c9077e643322741156152dc2a177dc5782b6fd1f4cb9a25a8a6999a1173ef6ac',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_supervised/agents/__init__.py': '69356b7634a1394c411d0f6efc5ea0c0871e3247f690c932c34b1fc2a8ab0f1d',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_supervised/agents/ppo_vtp.yaml': 'e72793832b880d900144840ef2b29eafb77d50ba3e4235be96b9dbc0474503e6',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_supervised/agents/ppo_weighted.yaml': '01f8ba55a03bf304d7d78fdf1e3aa071f4d70699b2c1c4b7d607eff76c486f7e',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_supervised/config.py': 'f6401cea7d6d89ce20bbf2c6d832cedca22fda5d3f659facd67f34512dbe5906',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_supervised/config_weighted.py': 'ee9376ce2e86744e3b7616c4f1fc0da3b65c40b35340072213c4b675c68ab50c',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_supervised/optimization.py': '99e3cfa18b94aff0634f9faecc6b885f6cd4e1c6f2e8fe7105578255dcbffa60',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_supervised/registration.py': '36c44378f77c7f53868bb568bc17d3581fc4c01f092ec54c5deb974c7eb62ce9',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pos_supervised/update.py': 'ed280aeb82304f1837ad4adc419b06a61e80a9eaec32c80bb0a75802f2e42e98',
    'source/tacex_tasks/tacex_tasks/paper_grasping/runtime.py': '420a1096ca09c8baf9d20506683615f38ff7f1383f6734e9b8752fe0319277da',
}


BEFORE_VISUAL_PRETRAINING = {**AFTER_VISUAL_SUPERVISED, SELF_PATH: 'de3ec0d3b52b72f4965351b0251e442da858dc2664e469eeefc7914f8a88d44c'}
AFTER_VISUAL_PRETRAINING = {
    **AFTER_VISUAL_SUPERVISED,
    'scripts/paper_grasping/evaluate_800.py': 'ad89dbdd6d7e7525d96121291e00005aa4d9b27711bd5d770a0a05e9e537de58',
    'scripts/paper_grasping/prepare_visual_pretraining.py': '22980c995781c59344223164b8452a231e2e7af07c63a5a1ae7c25497242abf9',
    'scripts/paper_grasping/pretrain_visual_encoder.py': '5bae6fd2db7d04934b670f9cbd2049978d18145ab51057664fdc5ec6e2f10526',
    'source/tacex_tasks/tacex_tasks/paper_grasping/encoders.py': 'cc341fe36c2f29eec8cfe8cdaa9c03d121432808ea6982716fff0dd730eadb8f',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/__init__.py': 'bd6e7622810e1101817443cfcf39166370073e4b282107208076abf36d08a64f',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pretrained/__init__.py': '7041779551a834a8dbf56c7aacdf4a5d3982c5c78bce11994765eb3fce0d4d82',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pretrained/agents/__init__.py': '1a977f1b3b0550f00cb722a93595a4a11d91dbea040be3c9e720e4bfe31ee664',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pretrained/agents/ppo_vtp.yaml': 'b4ab4f16aa680b356802c7872264e08f0597c85cfa79b855a899294192367944',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pretrained/agents/ppo_weighted.yaml': '5d8791e3dedd0fab186c29c3dd2489773cb289f59ef9cf1ea1e21ba69d8dcd9d',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pretrained/config.py': '7d93568240eaadbfb1be3aedad1662b41a88cef1b4857a60079dc281d7376e63',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pretrained/config_weighted.py': '1569431e6e5e75fb87d5c009699a22562bf9441863868d526ecd36aa7db85f9c',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pretrained/env.py': 'e88881b1aa961227c3a105163027c8edecbf1e23c406aa217063b40f2b3587c8',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/visual_pretrained/registration.py': 'ea1034a8c173317c4d583182facbefd5d4308a8e7f171f6649bd7816a2b28718',
    'source/tacex_tasks/tacex_tasks/paper_grasping/runtime.py': '4bf216a166333f91785234bd3b22737a9bf02a1a0901e2f3b55fa018abce70ab',
    'source/tacex_tasks/tacex_tasks/paper_grasping/visual_pretraining/__init__.py': '0b4809d8ae9b25befa5fb9d07d05d090801d34b26d31ceee9e450ebec94acdf0',
    'source/tacex_tasks/tacex_tasks/paper_grasping/visual_pretraining/artifact.py': '85a576984aff843dad06bfe40928daabec07e0f40fb056ef9b191da1f9c0d137',
    'source/tacex_tasks/tacex_tasks/paper_grasping/visual_pretraining/data.py': 'ad50a369821518edf70da372e0d4041e9471622eba3b81d082dbaa8ef370650d',
    'source/tacex_tasks/tacex_tasks/paper_grasping/visual_pretraining/model.py': 'd4c9321584c17bfaa3e6db898c0c334db0e4edf7ba3e2a4bc41a388353cc809a',
    'source/tacex_tasks/tacex_tasks/paper_grasping/visual_pretraining/training.py': 'ef0a460578e8ec793f4ff916074c821b324d9b9c81d29019f8391b08613435d1',
}


BEFORE_PRETRAINING_ANNOTATION_BATCHING = {**AFTER_VISUAL_PRETRAINING, SELF_PATH: '2e703629fbd01ae5114152993831fb1041c233fc549b4f100ca5014d51d2084a'}
AFTER_PRETRAINING_ANNOTATION_BATCHING = {
    **AFTER_VISUAL_PRETRAINING,
    'scripts/paper_grasping/prepare_visual_pretraining.py': 'bcafe75a6637649b10ef89988054faaea4e5d871567d716116a2daa10980062c',
    'source/tacex_tasks/tacex_tasks/paper_grasping/visual_pretraining/annotation.py': '486dc604e64097c1ed739c83a2bf31d1205f2fdf6f5ffeecacaf92d3428c4130',
}


BEFORE_PRETRAINED_SMOKE_ENTRY = {**AFTER_PRETRAINING_ANNOTATION_BATCHING, SELF_PATH: '4e978ca8e799bdda55d3d73cb1a23b09117308a8790c56ad5e535e89093f9370'}
AFTER_PRETRAINED_SMOKE_ENTRY = {
    **AFTER_PRETRAINING_ANNOTATION_BATCHING,
    'scripts/paper_grasping/smoke.py': 'b862f72a05ea8530125e521ada2c898a489db58216a31b8905dc9745a29fa7a3',
}

BEFORE_SPATIAL_TOUCH = {**AFTER_PRETRAINED_SMOKE_ENTRY, SELF_PATH: 'c9da3df6ec89b802640a9dcf154954fe2ad9b055e8e8223d4c8602cded5eeeae'}
AFTER_SPATIAL_TOUCH = {
    **AFTER_PRETRAINED_SMOKE_ENTRY,
    'scripts/paper_grasping/evaluate_800.py': '6f57f6b41173eb532edadfe534466c6dc541b7be68df65909ba35c6d92b5119a',
    'scripts/paper_grasping/prepare_tactile_pretraining.py': '00332c5bc4525bd58a92b44f0918a45836a87d9437e4a31b07dfb41f946c06af',
    'scripts/paper_grasping/pretrain_tactile_encoder.py': 'a1c87546cd65a1a8d23bc3b2df4ebcb30527905dd3c6351ec42c01f44a06cd05',
    'scripts/paper_grasping/smoke_spatial.py': 'fbabd107967695ddfca53b32a7ca5dff403aa0672006bbaa69e076a5a8d0c256',
    'source/tacex/tacex/simulation_approaches/gpu_taxim/sim/taxim_torch.py': '22e1becac21aaac67db5aa90d8c28f6b3a8474cd7ac5215de8d5bbb2ade0f76b',
    'source/tacex/tacex/simulation_approaches/gpu_taxim/taxim_sim.py': '3394b6ef84d5048d4aaea0d03ebb25456537825e40c50f60f2eb6641e76b5491',
    'source/tacex_tasks/tacex_tasks/paper_grasping/encoders.py': '25a6777b918a968d4e1fc852720d8a4cabbe06612addca351e551b84b922b338',
    'source/tacex_tasks/tacex_tasks/paper_grasping/env.py': '7408b2bfc3a1ecef0ddaff837a6823ec5abdefc65bc6d654f58d9a92bc7ffa89',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/__init__.py': '528be521f59a8f8a04b709a745f132a786e1685baebc8104cb879f7afa6930c5',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/spatial_pretrained/__init__.py': '5eb6e6360af12deb83fca2326b4ce4638d3be3ad1e59ca2dd2bf58b67a83ec57',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/spatial_pretrained/agents/__init__.py': 'decc2950287a8827fc39ff9ba3f1c0e7e1cc46e46bc324e3e2c11cc217b1485a',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/spatial_pretrained/agents/ppo_dual.yaml': 'c95a581ea8f70ac7cc00d0072aea0a5e4ed2a9683d8bfaa0f0bedefcffe4f9a9',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/spatial_pretrained/agents/ppo_visual.yaml': '15eaeca6ae5c8946fde3b2551c1f52c589a66326728704d39d2843c23e7bfe54',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/spatial_pretrained/config_dual.py': 'b2f361e759b606fbd95c3668a71d30630801063908d8b47b1e55c424497d58ef',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/spatial_pretrained/config_visual.py': 'a6d2ccfdc46076c335ef58ecc0381bfbecb90472a439f24163fea91903e40e0a',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/spatial_pretrained/env.py': 'aabf492031c2ad4a7830d88f204f24e16e831ae1dee09f7fd5d80d7efcb7e8b3',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/spatial_pretrained/registration.py': '9063879a2a919ba6e07c0a5c7d9186db855188adf70d6369cfca4485b68f68d0',
    'source/tacex_tasks/tacex_tasks/paper_grasping/runtime.py': '0f0604a7c352fa55860b5a1a300165fb0640965183c2fb372b8ce3563766a1ff',
    'source/tacex_tasks/tacex_tasks/paper_grasping/tactile_pretraining/__init__.py': 'b7fa2a17d2d89f8fd965bfbcf2b469c2152c4836fa36e5bbc654a1b927d248aa',
    'source/tacex_tasks/tacex_tasks/paper_grasping/tactile_pretraining/artifact.py': '80e738b3af524da63c56635ee4cb950f81fc8162fbefa284a959e54cdf5a933c',
    'source/tacex_tasks/tacex_tasks/paper_grasping/tactile_pretraining/collection.py': 'f3b5c7d86fe08d31f05de98c59e44c1621e401c7825c828b274463b9c4d56894',
    'source/tacex_tasks/tacex_tasks/paper_grasping/tactile_pretraining/data.py': '312a6a84cd4b3b9403264c7d4a6ee00106febd134c64bc2a3f5041457c651201',
    'source/tacex_tasks/tacex_tasks/paper_grasping/tactile_pretraining/model.py': 'b18218a394a8858934d893aa9296f8d48af87bf33788388fc4bc2ad13c653991',
    'source/tacex_tasks/tacex_tasks/paper_grasping/tactile_pretraining/training.py': 'e4dc730ae7b191866113314fa73cfad05b09f4d6619c520813bc1752f6020f9e',
    'source/tacex_tasks/tacex_tasks/paper_grasping/visual_pretraining/artifact.py': '5e5a7bbefb8c3aedcc17dca70b2b07888955faad3b088f34e2f6975603b94211',
}

BEFORE_GLOBAL_TOUCH = {**AFTER_SPATIAL_TOUCH, SELF_PATH: '8716ef0adab5bb6e1397905407b4148920605abd32ce7e1c7fc78d02eab08fed'}
AFTER_GLOBAL_TOUCH = {
    **AFTER_SPATIAL_TOUCH,
    'scripts/paper_grasping/pretrain_tactile_encoder.py': '7313715b837f9b1066663445686028418e0f75a1b1f286427381dcdce8be680f',
    'scripts/paper_grasping/smoke_spatial.py': '2c920dfcddc08e106616344777bd959753f90ad41021f9c7f2a3cc66afa7296d',
    'source/tacex_tasks/tacex_tasks/paper_grasping/encoders.py': 'a4b6a779d9d8eb7260eee7c545f08264220eee8e559907a44e67626313333998',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/__init__.py': '63c371a3470de29590f93fda37da588fbdab1664b1b9310b10143914ee03defe',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/spatial_pretrained/agents/ppo_global.yaml': '6f1469c014d96f7efd44f7d329fdcd60ad15d65812a5b6411d0494942da98b76',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/spatial_pretrained/config_global.py': '58ea3f44d1f89403afb5e8505d23bb1c01e3da298b93764f76e161e3bfe3f1f7',
    'source/tacex_tasks/tacex_tasks/paper_grasping/methods/spatial_pretrained/env.py': '659fc1389e0a695b8f954cc545eb7f26b3899e5b2114d00e44e62b00e207e0f7',
    'source/tacex_tasks/tacex_tasks/paper_grasping/tactile_pretraining/artifact.py': 'e2d524aa3aad43ef97bc315d9827ded6b66ddb2d338185098a512333eb165cc5',
    'source/tacex_tasks/tacex_tasks/paper_grasping/tactile_pretraining/model.py': '982e0f48aee4ab1b592121a959207c88077eabd282b125c53f03870af3112368',
    'source/tacex_tasks/tacex_tasks/paper_grasping/tactile_pretraining/training.py': '56792fde662faadef9da4fffe64ca0693822d6e0c0f31f7cb80b6a22cec8ac07',
}
