from collections import OrderedDict
import numpy as np
import math

class CentroidTracker:
    def __init__(self, maxDisappeared=50):
        # 다음 부여할 객체 ID 번호
        self.nextObjectID = 0
        # 현재 추적 중인 객체들 {ID: 중심점(x,y)}
        self.objects = OrderedDict()
        # 특정 ID가 며칠 동안 안 보였는지 카운트
        self.disappeared = OrderedDict()
        # 사라진 것으로 간주할 최대 프레임 수
        self.maxDisappeared = maxDisappeared

    def register(self, centroid):
        # 새로운 객체 등록 (ID 부여)
        self.objects[self.nextObjectID] = centroid
        self.disappeared[self.nextObjectID] = 0
        self.nextObjectID += 1

    def deregister(self, objectID):
        # 객체 삭제
        del self.objects[objectID]
        del self.disappeared[objectID]

    def update(self, rects):
        # 입력: 이번 프레임에서 감지된 박스들 [(sx, sy, ex, ey), ...]
        # 출력: 현재 추적 중인 객체들 (ID 포함)

        # 1. 감지된 게 없으면 모두 '사라짐' 카운트 증가
        if len(rects) == 0:
            for objectID in list(self.disappeared.keys()):
                self.disappeared[objectID] += 1
                if self.disappeared[objectID] > self.maxDisappeared:
                    self.deregister(objectID)
            return self.objects

        # 2. 이번 프레임 박스들의 중심점 계산
        inputCentroids = np.zeros((len(rects), 2), dtype="int")
        for (i, (startX, startY, endX, endY)) in enumerate(rects):
            cX = int((startX + endX) / 2.0)
            cY = int((startY + endY) / 2.0)
            inputCentroids[i] = (cX, cY)

        # 3. 추적 중인 객체가 없으면 모두 새로 등록
        if len(self.objects) == 0:
            for i in range(0, len(inputCentroids)):
                self.register(inputCentroids[i])

        # 4. 기존 객체들과 거리 비교하여 매칭
        else:
            objectIDs = list(self.objects.keys())
            objectCentroids = list(self.objects.values())

            # [수정됨] Scipy 없이 거리 계산 (Euclidean Distance)
            # D = dist.cdist(np.array(objectCentroids), inputCentroids) 대체 코드
            obj_centroids_arr = np.array(objectCentroids)
            input_centroids_arr = inputCentroids
            
            # 방송(Broadcasting)을 이용한 거리 계산
            # (N, 1, 2) - (1, M, 2) -> (N, M, 2) -> 제곱 -> 합 -> 루트
            diff = obj_centroids_arr[:, np.newaxis, :] - input_centroids_arr[np.newaxis, :, :]
            D = np.sqrt(np.sum(diff ** 2, axis=2))

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            usedRows = set()
            usedCols = set()

            for (row, col) in zip(rows, cols):
                if row in usedRows or col in usedCols:
                    continue

                objectID = objectIDs[row]
                self.objects[objectID] = inputCentroids[col]
                self.disappeared[objectID] = 0

                usedRows.add(row)
                usedCols.add(col)

            # 매칭되지 않은 기존 객체 처리 (사라짐 카운트 증가)
            unusedRows = set(range(0, D.shape[0])).difference(usedRows)
            for row in unusedRows:
                objectID = objectIDs[row]
                self.disappeared[objectID] += 1
                if self.disappeared[objectID] > self.maxDisappeared:
                    self.deregister(objectID)

            # 매칭되지 않은 새 박스 처리 (새 객체 등록)
            unusedCols = set(range(0, D.shape[1])).difference(usedCols)
            for col in unusedCols:
                self.register(inputCentroids[col])

        return self.objects
