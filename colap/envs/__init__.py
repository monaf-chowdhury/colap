import gymnasium

ENTRY_POINTS = {
    'swm/TwoRoomTrap-v0': 'colap.envs.tworoom:TwoRoomTrapEnv',
    'swm/TwoRoomBridge-v0': 'colap.envs.tworoom:TwoRoomBridgeEnv',
    'swm/TwoRoomSlip-v0': 'colap.envs.tworoom:TwoRoomSlipEnv',
    'swm/TwoRoomLockedDoor-v0': 'colap.envs.tworoom:TwoRoomLockedDoorEnv',
    'swm/PushTPit-v0': 'colap.envs.pusht:PushTPit',
    'swm/PushTPusherPit-v0': 'colap.envs.pusht:PushTPusherPit',
    'swm/OGBCubeDrop-v0': 'colap.envs.cube:CubeDropEnv',
    'swm/ReacherHazard-v0': 'colap.envs.reacher:ReacherHazard',
    'swm/ReacherHazardThin-v0': 'colap.envs.reacher:ReacherHazardThin',
}

for _id, _entry_point in ENTRY_POINTS.items():
    if _id not in gymnasium.registry:
        gymnasium.register(id=_id, entry_point=_entry_point)
