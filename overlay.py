"""Draw func adds license plate"""
from collections import defaultdict
from itertools import chain

import cv2

from savant_rs.draw_spec import LabelDraw, ObjectDraw

from savant.deepstream.drawfunc import NvDsDrawFunc
from savant.meta.object import ObjectMeta
from savant.deepstream.meta.frame import BBox, NvDsFrameMeta
from savant.utils.artist import Artist, Position

from traffic_analizer.utils import Direction, RandColorIterator




class Overlay(NvDsDrawFunc):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.obj_colors = defaultdict(lambda: next(RandColorIterator()))

    def override_draw_spec(
        self, object_meta: ObjectMeta, draw_spec: ObjectDraw
    ) -> ObjectDraw:
        """Override draw spec for objects with label 'lpd' (license plate detection).
        Add classifier attributes labels to the object visualisation.
        """
        if object_meta.label == 'lpd':

            # drawing a licence plate instead of the label or empty label
            attr_meta = object_meta.get_attr_meta('LPRNet', 'lpr')
            if attr_meta is not None:
                new_label_format = [str(attr_meta.value)]
            else:
                new_label_format = ['']

            draw_spec = ObjectDraw(
                bounding_box=draw_spec.bounding_box,
                label=LabelDraw(
                    font_color=draw_spec.label.font_color,
                    border_color=draw_spec.label.border_color,
                    background_color=draw_spec.label.background_color,
                    padding=draw_spec.label.padding,
                    font_scale=draw_spec.label.font_scale,
                    thickness=draw_spec.label.thickness,
                    format=new_label_format,
                    position=draw_spec.label.position,
                ),
                central_dot=draw_spec.central_dot,
                blur=draw_spec.blur,
            )
        
        if object_meta.label == 'Car':
            new_label_format = draw_spec.label.format

            # one attribute per line
            # if there's no specific attribute for the object on this frame
            # reserve a line for it anyway
            # so that the object's labels don't jump up and down
            attr_meta = object_meta.get_attr_meta('Secondary_CarColor', 'car_color')
            if attr_meta is not None:
                new_label_format += [str(attr_meta.value)]
            else:
                new_label_format += ['']

            attr_meta = object_meta.get_attr_meta('Secondary_CarMake', 'car_make')
            if attr_meta is not None:
                new_label_format += [str(attr_meta.value)]
            else:
                new_label_format += ['']

            attr_meta = object_meta.get_attr_meta('Secondary_VehicleTypes', 'car_type')
            if attr_meta is not None:
                new_label_format += [str(attr_meta.value)]
            else:
                new_label_format += ['']

            draw_spec = ObjectDraw(
                bounding_box=draw_spec.bounding_box,
                label=LabelDraw(
                    font_color=draw_spec.label.font_color,
                    border_color=draw_spec.label.border_color,
                    background_color=draw_spec.label.background_color,
                    padding=draw_spec.label.padding,
                    font_scale=draw_spec.label.font_scale,
                    thickness=draw_spec.label.thickness,
                    format=new_label_format,
                    position=draw_spec.label.position,
                ),
                central_dot=draw_spec.central_dot,
                blur=draw_spec.blur,
            )

        return draw_spec
    
    def draw_on_frame(self, frame_meta: NvDsFrameMeta, artist: Artist):
        super().draw_on_frame(frame_meta, artist)
        line_to = None
        line_from = None
        entries_n = None
        exits_n = None
        for obj_meta in frame_meta.objects:
            if obj_meta.is_primary:
                line_from = obj_meta.get_attr_meta('analytics', 'line_from')
                line_to = obj_meta.get_attr_meta('analytics', 'line_to')
                entries_n = obj_meta.get_attr_meta('analytics', 'entries_n')
                exits_n = obj_meta.get_attr_meta('analytics', 'exits_n')
            else:
                # mark obj center as it is used for entry/exit detection
                color = self.obj_colors[(frame_meta.source_id, obj_meta.track_id)]
                center = round(obj_meta.bbox.xc), round(obj_meta.bbox.yc)
                artist.add_circle(center, 3, color, cv2.FILLED)

                # add entry/exit label if detected
                entries = obj_meta.get_attr_meta_list(
                    'lc_tracker', Direction.entry.name
                )
                exits = obj_meta.get_attr_meta_list('lc_tracker', Direction.exit.name)
                entry_events_meta = entries if entries is not None else []
                exit_events_meta = exits if exits is not None else []
                offset = 20
                for attr_meta in chain(entry_events_meta, exit_events_meta):
                    direction = attr_meta.name
                    artist.add_text(
                        direction,
                        (int(obj_meta.bbox.left), int(obj_meta.bbox.top) + offset),
                        anchor_point_type=Position.LEFT_TOP,
                    )
                    offset += 20

        # draw boundary lines
        if line_from and line_to:
            pt1 = line_from.value[:2]
            pt2 = line_from.value[2:]
            artist.add_polygon([pt1, pt2], line_color=(255, 0, 0, 255))
            pt1 = line_to.value[:2]
            pt2 = line_to.value[2:]
            artist.add_polygon([pt1, pt2], line_color=(0, 0, 255, 255))

        # manually refresh (by filling with black) frame padding used for drawing
        # this workaround avoids rendering problem where drawings from previous frames
        # are persisted on the padding area in the next frame
        frame_w, _ = artist.frame_wh
        artist.add_bbox(
            BBox(
                frame_w // 2,
                self.overlay_height // 2,
                frame_w,
                self.overlay_height,
            ),
            border_width=0,
            bg_color=(0, 0, 0, 0),
        )
        # add entries/exits counters
        entries_n = entries_n.value if entries_n is not None else 0
        exits_n = exits_n.value if exits_n is not None else 0
        artist.add_text(
            f'Entries: {entries_n}',
            (50, 50),
            2.5,
            5,
            anchor_point_type=Position.LEFT_TOP,
        )
        artist.add_text(
            f'Exits: {exits_n}',
            (600, 50),
            2.5,
            5,
            anchor_point_type=Position.LEFT_TOP,
        )
