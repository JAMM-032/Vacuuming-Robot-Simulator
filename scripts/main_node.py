#!/usr/bin/env python3

import cv2
import rospy
import smach
import actionlib
from yolov4 import Detector
from cv_bridge import CvBridge
from std_msgs.msg import String
from sensor_msgs.msg import Image
from smach_ros import SimpleActionState
from geometry_msgs.msg import Twist, Vector3
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from second_coursework.msg import EmptyActionAction, EmptyActionActionResult
from second_coursework.msg import CreateSemanticMapAction, CreateSemanticMapResult

obj_mapping = {
    "Kitchen" : {
        "microwave", "refrigerator", "bottle", "sink", "fork", "banana", "sandwich", "chair"
    },
    "Living-Room" : {
        "tvmonitor", "remote", "book", "clock", "diningtable", "chair"
    },
    "Garage" : {
        "bicycle", "car", "sports ball", "skateboard", "motorbike"
    },
    "Bedroom" : {
        "bottle", "laptop", "handbag", "tvmonitor", "sports ball", "skateboard", "chair", "bed"
    },
    "Bathroom" : {  
        "toothbrush", "toilet", "sink"
    }
}

room_list = obj_mapping.keys()

object_list = {obj for obj_list in obj_mapping.values() for obj in obj_list}

loc_mapping = {
    'A' : (2, 8.39),
    'B' : (6.04, 8.23),
    'C' : (10.7, 8.29),
    'D' : (2.03, 3.14),
    'E' : (6.16, 3.08),
    'F' : (10.6, 2.48)
}

letters = loc_mapping.keys()

class RoomMap:
    """
    Stores mappings for the semantic map.
    
    Keys are letters corresponding to each
    room and values are the names of each room.
    """

    mapping = {
        'A': None,
        'B': None,
        'C': None,
        'D': None,
        'E': None,
        'F': None,
    }

def gen_2d_goal(x, y):
    """
    Generates a new move base goal based only on the x and y values.
    """

    goal = MoveBaseGoal()
    goal.target_pose.header.stamp = rospy.get_rostime()
    goal.target_pose.header.frame_id = 'map'

    goal.target_pose.pose.position.x = x
    goal.target_pose.pose.position.y = y

    goal.target_pose.pose.orientation.w = 1.0

    return goal

class TurnState(smach.State):
    """
    Turn the robot to prevent it from being turned off and
    'discover' other objects in the room.
    """

    def __init__(self):
        smach.State.__init__(self, outcomes=['success'])
        self.vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)

        self.turn_vel = Twist(linear=Vector3(0.0, 0.0, 0.0), angular=Vector3(0.0, 0.0, 1.0))

    def execute(self, ud):

        self.vel_pub.publish(self.turn_vel)
        rospy.sleep(0.3)

        return 'success'

class RoomDetection(smach.State):
    """
    Identify the current room based on all objects detected whilst in the room.
    
    Updates the mapping when the current room is identified.
    """

    def __init__(self):
        smach.State.__init__(self, outcomes=['turn', 'room_detected'],
                             input_keys=['current_room'],
                             io_keys=['result'])

        self.cv_image = None
        self.objects = set()
        self.bridge = CvBridge()
        self.img_updated = False

        self.speech_pub = rospy.Publisher('/speech', String, queue_size=10)

        self.cam_sub = rospy.Subscriber('/camera/image', Image, self.img_callback, queue_size=10)

        self.detector = Detector(gpu_id=0, config_path='/opt/darknet/cfg/yolov4.cfg',
                                weights_path='/opt/darknet/yolov4.weights',
                                lib_darknet_path='/opt/darknet/libdarknet.so',
                                meta_path='/home/jamm/ros_ws/src/second_coursework/cfg/coco.data')


    def img_callback(self, new_img):
        self.cv_image = self.bridge.imgmsg_to_cv2(new_img, desired_encoding='bgr8')
        self.img_updated = True


    def yolo_detections(self):
        """
        Use YOLO to detect all objects within the current image and
        return the set of detected objects.
        """

        # resize scales the image so it doesn't truncate the image array
        img_arr = cv2.resize(self.cv_image, (self.detector.network_width(), self.detector.network_height()))
        detections = self.detector.perform_detect(image_path_or_buf=img_arr, show_image=True)

        detected_objects = set()

        for detection in detections:
            
            # only add to the set if the detected object is relavant to any of the rooms
            if detection.class_name in object_list:
                rospy.loginfo(f'{detection.class_name.ljust(10)} | {detection.class_confidence * 100:.1f} %')
                detected_objects.add(detection.class_name)

        return detected_objects


    @staticmethod
    def is_unique_room(obj_list):
        """
        Determines if the given object list uniquely identifies a room.

        Returns True if exactly 1 room shares the highest number of objects with obj_list,
        returns False otherwise.
        """

        # for each object count, store number of times it appears.
        obj_count = dict()
        max_len = 0

        for objs in obj_mapping.values():

            # number of objects shared between object list and current room.
            n_objs = len(objs.intersection(obj_list))

            # update the frequency of the current room's intersection count.
            obj_count[n_objs] = obj_count.get(n_objs, 0) + 1

            if n_objs > max_len:
                max_len = n_objs

        return obj_count[max_len] == 1


    @staticmethod
    def find_room(obj_list):
        """
        Given the set of objects, it figures out which room
        contains the most objects from the object list.
        If there are multiple rooms with same # of objects
        it returns the first found.

        Returns 'unknown' if the all rooms have no objects common with the list.
        """

        max_len = 0
        room_found = 'unknown'

        for room, objs in obj_mapping.items():

            n_objs = len(objs.intersection(obj_list))

            # if current room's object count exceeds current maximum
            # set it as the new room.
            if n_objs > max_len:
                max_len = n_objs
                room_found = room

        return room_found

    def execute(self, ud):

        if self.img_updated:
            self.img_updated = False
            new_objs = self.yolo_detections()
            self.objects.update(new_objs)

        # if the object list matches a room uniquely
        if RoomDetection.is_unique_room(self.objects):
            room = RoomDetection.find_room(self.objects)
            self.objects.clear()

            rospy.loginfo(f'Room {ud.current_room} is {room}!')
            self.speech_pub.publish(String(data=f'Room {ud.current_room} is {room}'))
            ud.result[ud.current_room] = room
            
            return 'room_detected'

        return 'turn'


class MainState(smach.State):
    """
    Main state that controls which room to move to and stops
    the state machine when all rooms have been visited/identified.
    """

    def __init__(self):
        smach.State.__init__(self, outcomes=['finished', 'move_to_room'],
                             output_keys=['new_room_pos', 'current_room'])
        self.rooms = ['A', 'D', 'E', 'B', 'C', 'F']
        self.current_index = 0

    def execute(self, ud):

        if self.current_index == len(self.rooms):
            return 'finished'

        # get the next room to move to
        current_room = self.rooms[self.current_index]
        self.current_index += 1
        
        rospy.loginfo(f'Trying to move to room {current_room}.')

        goal = gen_2d_goal(*loc_mapping[current_room])
        ud.new_room_pos = goal.target_pose
        
        ud.current_room = current_room

        return 'move_to_room'


class SemanticMapServer:


    def __init__(self, mapping):
        self.server = actionlib.SimpleActionServer('/create_semantic_map', CreateSemanticMapAction, self.room_detection_sm, auto_start=False)

        self.room_map = mapping
        self.finished_once = False

        self.server.start()

    def room_detection_sm(self, request):
        """
        Execute the '/create_semantic_map' action.
        """
        rospy.loginfo('Started mapping out all the rooms!')

        sm = smach.StateMachine(outcomes=['finished', 'aborted', 'preempted'])
        sm.userdata.result = dict()

        with sm:

            smach.StateMachine.add('MAIN', MainState(),
                                transitions={'finished' : 'finished', 'move_to_room' : 'GO_TO_GOAL'},
                                remapping={'new_room_pos' : 'target_pose', 'result' : 'result', 'current_room' : 'current_room'})

            smach.StateMachine.add('TURN', TurnState(),
                                transitions={'success' : 'DETECT_ROOM'})

            smach.StateMachine.add('GO_TO_GOAL', SimpleActionState('/move_base', MoveBaseAction, goal_slots=['target_pose']),
                                transitions={'succeeded' : 'DETECT_ROOM', 'aborted' : 'aborted', 'preempted' : 'preempted'})

            smach.StateMachine.add('DETECT_ROOM', RoomDetection(),
                                   transitions={'turn' : 'TURN', 'room_detected' : 'MAIN'},
                                   remapping={'result' : 'result', 'current_room' : 'current_room'})

        rospy.sleep(2)

        outcome = sm.execute()
        
        print(sm.userdata.result)
        print(outcome)

        self.room_map.mapping = sm.userdata.result

        result = CreateSemanticMapResult()

        result.A = sm.userdata.result['A']
        result.B = sm.userdata.result['B']
        result.C = sm.userdata.result['C']
        result.D = sm.userdata.result['D']
        result.E = sm.userdata.result['E']
        result.F = sm.userdata.result['F']

        self.finished_once = True

        if outcome == 'finished':
            self.server.set_succeeded(result)
        else:
            self.server.set_aborted(result)

    def finished_at_least_once(self):
        return self.finished_once

class GetHelpServer:

    def __init__(self, map_server, mapping):

        self.server = actionlib.SimpleActionServer('/get_help', EmptyActionAction,
                                                   self.get_help_processing, auto_start=False)

        self.spoken_text = String()
        self.speech_updated = False

        self.map_server = map_server
        self.room_map = mapping

        self.vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
        self.velocity = Twist(linear=Vector3(1.0, 0.0, 0.0), angular=Vector3(0.0, 0.0, 0.0))

        self.speech_sub = rospy.Subscriber('/speech_recognition/final_result', String,
                                      self.speech_str_cb, queue_size=10)
        self.server.start()

    def get_help_processing(self, request):
        """
        Execute the '/get_help' action.
        """

        if not self.map_server.finished_at_least_once():
            rospy.logerr("The semantic map has not been created yet!!!")
            self.server.set_aborted()
            return

        goal_client = actionlib.SimpleActionClient('/move_base', MoveBaseAction)
        goal_client.wait_for_server()

        # Go to the living-room first
        goal_client.send_goal_and_wait(gen_2d_goal(*self.room_to_pos("Living-Room")))
        self.vel_pub.publish(self.velocity)

        obj, dest_room = None, None

        while not rospy.is_shutdown() and (obj, dest_room) == (None, None):
            if self.speech_updated:
                self.speech_updated = False
                obj, dest_room = self.parse_obj_and_loc(self.spoken_text.data)
                rospy.loginfo(f'{obj}, {dest_room}')

        if rospy.is_shutdown():
            self.server.set_aborted()
            return 

        # find source room from the object
        src_room = GetHelpServer.get_room_from_obj(obj)

        rospy.loginfo(f"The chosen object and room are: {obj}, {dest_room}")
        rospy.loginfo(f"Source: {src_room} | Destination: {dest_room}")

        # create goals for source and destination rooms
        src_goal = gen_2d_goal(*self.room_to_pos(src_room))
        dest_goal = gen_2d_goal(*self.room_to_pos(dest_room))

        rospy.loginfo(f'Going to the {src_room}!')
        goal_client.send_goal_and_wait(src_goal)
        
        self.vel_pub.publish(self.velocity)

        rospy.loginfo('Waiting 10 seconds...')
        rospy.sleep(10)

        rospy.loginfo(f'Now going to the {dest_room}!')
        goal_client.send_goal_and_wait(dest_goal)

        self.server.set_succeeded(EmptyActionActionResult())

    def room_to_pos(self, room_string):
        """
        Converts the room name into the 2d coodinate of the room
        on the rviz map.
        """

        room_letter = 'A'

        for letter in letters:
            if room_string == self.room_map.mapping[letter]:
                room_letter = letter

        return loc_mapping[room_letter]

    @staticmethod
    def parse_obj_and_loc(string):
        """
        Extracts the object and room name from the given string (spoken text).

        Processes the string by removing spaces and making it lowercase,
        then iterates through all objects/rooms trying to find a specific
        object and room.

        Returns (None, None) if either object or room is not found,
        else returns (object, room).
        """

        temp_string = string.replace(' ', '').lower()

        obj = None
        room_name = None

        # for parsing the object name
        for item in object_list:
            temp_obj = item.replace(' ', '').lower()
            # check whether the processed object string is a substring of the spoken text.
            if temp_obj in temp_string:
                obj = item

        # parse the room name (destination room)
        for room in room_list:
            temp_room = room.replace('-', '').lower()
            # check whether the processed room string is a substring of the spoken text.
            if temp_room in temp_string:
                room_name = room

        if obj is None or room_name is None:
            return None, None

        return obj, room_name

    @staticmethod
    def get_room_from_obj(obj):
        """
        Iterates through each room, checking whether the given object is present within it.

        Returns the first room (order based on obj_mapping) containing that object.
        """

        for room in obj_mapping.keys():
            if obj in obj_mapping[room]:
                return room

        return None

    def speech_str_cb(self, new_data):
        """
        Callback for speech to text model.

        Updates a boolean to say the data stored in spoken_text is up-to-date.
        """
        self.spoken_text.data = new_data.data
        self.speech_updated = True


if __name__ == "__main__":
    rospy.init_node("my_action_server")

    result = RoomMap()

    map_creation_server = SemanticMapServer(result)
    get_help_server = GetHelpServer(map_creation_server, result)

    rospy.spin()
