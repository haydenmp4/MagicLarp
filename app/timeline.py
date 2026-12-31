from PySide6.QtCore import Qt, Signal, QRect
from PySide6.QtGui import QImage, QColor, QPainter
from PySide6.QtWidgets import QWidget
import cv2
from app.video import Reader


def thumbnails(job, clip):
    items = []
    with Reader(clip) as reader:
        for i in range(min(len(clip.pts),16)):
            job.control.check()
            frame = reader.read(i*len(clip.pts)//16 if len(clip.pts)>=16 else i)
            small = cv2.resize(frame, (96,50), interpolation=cv2.INTER_AREA)
            items.append(QImage(small.data,96,50,288,QImage.Format_RGB888).copy())
    return items


class Timeline(QWidget):
    seek = Signal(int)

    def __init__(self):
        super().__init__()
        self.project = None
        self.thumbs = []
        self.setMinimumHeight(96)
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)

    def scale(self):
        return max(1,self.width()-106) / len(self.project.clip.pts)

    def mousePressEvent(self,event):
        if self.project:
            i = int((event.position().x()-104)/self.scale())
            self.seek.emit(max(0,min(i,len(self.project.clip.pts)-1)))

    def mouseMoveEvent(self,event):
        if event.buttons() & Qt.LeftButton:
            self.mousePressEvent(event)

    def paintEvent(self,event):
        p = QPainter(self)
        p.fillRect(self.rect(),QColor("#14171f"))
        pr = self.project
        if not pr:
            return
        s = self.scale()
        count = len(pr.clip.pts)
        def x(i):
            return round(104+i*s)
        p.fillRect(x(pr.start),1,max(1,x(pr.end+1)-x(pr.start)),3,QColor("#4bd9c3"))
        p.setPen(QColor("#98a3ba"))
        for i in range(0,count,max(1,int(88/s))):
            p.drawText(x(i),20,str(i))
        width = self.width()-106
        if self.thumbs:
            tiles = max(1,round(width/71))
            for j in range(tiles):
                thumb = self.thumbs[j*len(self.thumbs)//tiles]
                p.drawImage(QRect(104+j*width//tiles,25,width//tiles-1,37),thumb)
        p.drawText(8,49,"SOURCE")
        for j,obj in enumerate(pr.objects):
            y = 67+j*24
            p.setPen(QColor("#53e2ca" if j==pr.active else "#a1abc1"))
            p.drawText(8,y+14,p.fontMetrics().elidedText(obj.name,Qt.ElideRight,90))
            p.fillRect(104,y,width,18,QColor("#282e39"))
            p.setOpacity(1 if obj.visible else .35)
            for key in obj.masks:
                i = int(key)
                p.fillRect(x(i),y+2,max(1,x(i+1)-x(i)),14,QColor("#287f79"))
            for key in obj.prompts:
                p.fillRect(x(int(key)),y, max(3,int(s)),18,QColor("#ffbd67"))
            p.setOpacity(1)
        p.fillRect(x(pr.index),0,2,self.height(),QColor("#ffffff"))
