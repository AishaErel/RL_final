#defines none, ask_front and ask_rear
# generates the response format for the neighboring vehicle’s predicted speed or short trajectory.
# message = {
#     "relative_position": ...,
#     "relative_speed": ...,
#     "predicted_speed": [...],
#     "predicted_position": [...]
# }
#also apply the communication cost

class CommunicationModel:
    def __init__(self) -> None:
        MSG_COSTS:dict[str:int] = {
            "low": 1,
            "med": 2,
            "high": 3
        }



    def gen_message(rel_pos:int, rel_speed:int, pred_speed:int, pred_pos:int) -> dict:
        result:dict = {
            "relative_position": rel_pos,
            "relative_speed": rel_speed,
            "predicted_speed": pred_speed,
            "predicted_position": pred_pos
        }
