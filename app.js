(() => {
    const video = document.getElementById('video');
    const overlay = document.getElementById('overlay');
    const ctx = overlay.getContext('2d');
    const placeholder = document.getElementById('placeholder');
    const videoWrapper = document.getElementById('videoWrapper');
    const fileInput = document.getElementById('fileInput');
    const uploadBtn = document.getElementById('uploadBtn');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const resetBtn = document.getElementById('resetBtn');
    const progressBar = document.getElementById('progressBar');
    const progressFill = document.getElementById('progressFill');
    const progressText = document.getElementById('progressText');
    const resultsSection = document.getElementById('resultsSection');
    const feedbackList = document.getElementById('feedbackList');
    const prevFrameBtn = document.getElementById('prevFrame');
    const nextFrameBtn = document.getElementById('nextFrame');
    const frameInfo = document.getElementById('frameInfo');

    const LANDMARKS = {
        LEFT_HIP: 23, RIGHT_HIP: 24,
        LEFT_KNEE: 25, RIGHT_KNEE: 26,
        LEFT_ANKLE: 27, RIGHT_ANKLE: 28,
        LEFT_HEEL: 29, RIGHT_HEEL: 30,
        LEFT_FOOT_INDEX: 31, RIGHT_FOOT_INDEX: 32,
        LEFT_SHOULDER: 11, RIGHT_SHOULDER: 12,
        NOSE: 0,
    };

    let pose = null;
    let framesData = [];
    let currentFrameIdx = 0;
    let isAnalyzing = false;

    function initPose() {
        pose = new Pose({
            locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/pose/${file}`,
        });
        pose.setOptions({
            modelComplexity: 2,
            smoothLandmarks: true,
            enableSegmentation: false,
            minDetectionConfidence: 0.6,
            minTrackingConfidence: 0.6,
        });
    }

    function angleBetween(a, b, c) {
        const v1 = { x: a.x - b.x, y: a.y - b.y };
        const v2 = { x: c.x - b.x, y: c.y - b.y };
        const dot = v1.x * v2.x + v1.y * v2.y;
        const m1 = Math.sqrt(v1.x * v1.x + v1.y * v1.y);
        const m2 = Math.sqrt(v2.x * v2.x + v2.y * v2.y);
        if (m1 === 0 || m2 === 0) return 0;
        let cosAngle = dot / (m1 * m2);
        cosAngle = Math.max(-1, Math.min(1, cosAngle));
        return Math.acos(cosAngle) * (180 / Math.PI);
    }

    function dist2D(a, b) {
        return Math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2);
    }

    function getMidpoint(a, b) {
        return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
    }

    function detectKickingLeg(landmarks) {
        const leftKnee = landmarks[LANDMARKS.LEFT_KNEE];
        const rightKnee = landmarks[LANDMARKS.RIGHT_KNEE];
        const leftAnkle = landmarks[LANDMARKS.LEFT_ANKLE];
        const rightAnkle = landmarks[LANDMARKS.RIGHT_ANKLE];
        const leftHip = landmarks[LANDMARKS.LEFT_HIP];
        const rightHip = landmarks[LANDMARKS.RIGHT_HIP];
        const leftShoulder = landmarks[LANDMARKS.LEFT_SHOULDER];
        const rightShoulder = landmarks[LANDMARKS.RIGHT_SHOULDER];

        const hipCenter = getMidpoint(leftHip, rightHip);
        const shoulderCenter = getMidpoint(leftShoulder, rightShoulder);

        const leftLegExtension = dist2D(leftKnee, leftAnkle);
        const rightLegExtension = dist2D(rightKnee, rightAnkle);

        const leftKneeAngle = angleBetween(leftHip, leftKnee, leftAnkle);
        const rightKneeAngle = angleBetween(rightHip, rightKnee, rightAnkle);

        const leftFootDist = dist2D(leftAnkle, hipCenter);
        const rightFootDist = dist2D(rightAnkle, hipCenter);

        const bodyVertical = Math.abs(shoulderCenter.y - hipCenter.y);
        const leftFootHeight = Math.abs(leftAnkle.y - hipCenter.y);
        const rightFootHeight = Math.abs(rightAnkle.y - hipCenter.y);

        let leftScore = 0;
        let rightScore = 0;

        if (leftFootDist > rightFootDist) leftScore += 2;
        else rightScore += 2;

        if (leftKneeAngle > rightKneeAngle + 10) leftScore += 2;
        else if (rightKneeAngle > leftKneeAngle + 10) rightScore += 2;

        if (leftFootHeight > bodyVertical * 0.3) leftScore += 1;
        if (rightFootHeight > bodyVertical * 0.3) rightScore += 1;

        return leftScore >= rightScore ? 'left' : 'right';
    }

    function calculateAngles(landmarks, kickingLeg) {
        const isLeft = kickingLeg === 'left';
        const hip = landmarks[isLeft ? LANDMARKS.LEFT_HIP : LANDMARKS.RIGHT_HIP];
        const knee = landmarks[isLeft ? LANDMARKS.LEFT_KNEE : LANDMARKS.RIGHT_KNEE];
        const ankle = landmarks[isLeft ? LANDMARKS.LEFT_ANKLE : LANDMARKS.RIGHT_ANKLE];
        const heel = landmarks[isLeft ? LANDMARKS.LEFT_HEEL : LANDMARKS.RIGHT_HEEL];
        const toe = landmarks[isLeft ? LANDMARKS.LEFT_FOOT_INDEX : LANDMARKS.RIGHT_FOOT_INDEX];
        const shoulder = landmarks[isLeft ? LANDMARKS.LEFT_SHOULDER : LANDMARKS.RIGHT_SHOULDER];

        const kneeAngle = angleBetween(hip, knee, ankle);
        const hipAngle = angleBetween(shoulder, hip, knee);
        const ankleAngle = angleBetween(knee, ankle, toe);

        const oppHip = landmarks[isLeft ? LANDMARKS.RIGHT_HIP : LANDMARKS.LEFT_HIP];
        const hipCenter = getMidpoint(hip, oppHip);
        const bodyLean = Math.abs(Math.atan2(shoulder.x - hipCenter.x, shoulder.y - hipCenter.y) * (180 / Math.PI));
        const normalizedLean = Math.min(bodyLean, 180 - bodyLean);

        const plantLeg = isLeft ? 'right' : 'left';
        const plantAnkle = landmarks[plantLeg === 'left' ? LANDMARKS.LEFT_ANKLE : LANDMARKS.RIGHT_ANKLE];
        const plantKnee = landmarks[plantLeg === 'left' ? LANDMARKS.LEFT_KNEE : LANDMARKS.RIGHT_KNEE];
        const plantHip = landmarks[plantLeg === 'left' ? LANDMARKS.LEFT_HIP : LANDMARKS.RIGHT_HIP];
        const plantKneeAngle = angleBetween(plantHip, plantKnee, plantAnkle);

        const oppAnkle = landmarks[plantLeg === 'left' ? LANDMARKS.RIGHT_ANKLE : LANDMARKS.LEFT_ANKLE];
        const stanceWidth = dist2D(plantAnkle, oppAnkle);
        const shoulderWidth = dist2D(landmarks[LANDMARKS.LEFT_SHOULDER], landmarks[LANDMARKS.RIGHT_SHOULDER]);
        const balance = shoulderWidth > 0 ? stanceWidth / shoulderWidth : 0;

        return {
            kneeAngle: Math.round(kneeAngle),
            hipAngle: Math.round(hipAngle),
            ankleAngle: Math.round(ankleAngle),
            bodyLean: Math.round(normalizedLean),
            plantKneeAngle: Math.round(plantKneeAngle),
            balance: Math.round(balance * 100) / 100,
        };
    }

    function scoreTechnique(angles) {
        let total = 0;
        const feedback = [];

        // Knee angle (ideal 130-170 at contact)
        let kneeScore;
        if (angles.kneeAngle >= 130 && angles.kneeAngle <= 170) {
            kneeScore = 95;
            feedback.push({ type: 'good', text: `Excellent knee extension at ${angles.kneeAngle} - good range for power transfer.` });
        } else if (angles.kneeAngle >= 110 && angles.kneeAngle <= 180) {
            kneeScore = 75;
            feedback.push({ type: 'warn', text: `Knee angle at ${angles.kneeAngle} - slightly outside optimal range (130-170).` });
        } else {
            kneeScore = 50;
            feedback.push({ type: 'bad', text: `Knee angle at ${angles.kneeAngle} - significantly outside optimal range. May reduce power.` });
        }
        total += kneeScore * 0.3;

        // Hip angle (ideal 140-180)
        let hipScore;
        if (angles.hipAngle >= 140 && angles.hipAngle <= 180) {
            hipScore = 90;
            feedback.push({ type: 'good', text: `Good hip extension at ${angles.hipAngle} - proper follow-through mechanics.` });
        } else if (angles.hipAngle >= 120) {
            hipScore = 70;
            feedback.push({ type: 'warn', text: `Hip angle at ${angles.hipAngle} - could extend more for better follow-through.` });
        } else {
            hipScore = 45;
            feedback.push({ type: 'bad', text: `Hip angle at ${angles.hipAngle} - limited hip extension, may restrict power.` });
        }
        total += hipScore * 0.25;

        // Ankle angle (ideal 80-100, locked ankle)
        let ankleScore;
        if (angles.ankleAngle >= 80 && angles.ankleAngle <= 100) {
            ankleScore = 95;
            feedback.push({ type: 'good', text: `Locked ankle at ${angles.ankleAngle} - excellent for clean ball contact.` });
        } else if (angles.ankleAngle >= 70 && angles.ankleAngle <= 110) {
            ankleScore = 70;
            feedback.push({ type: 'warn', text: `Ankle angle at ${angles.ankleAngle} - try to lock the ankle more firmly.` });
        } else {
            ankleScore = 45;
            feedback.push({ type: 'bad', text: `Ankle angle at ${angles.ankleAngle} - loose ankle reduces accuracy and power.` });
        }
        total += ankleScore * 0.2;

        // Body lean (ideal 5-25 degrees)
        let leanScore;
        if (angles.bodyLean >= 5 && angles.bodyLean <= 25) {
            leanScore = 90;
            feedback.push({ type: 'good', text: `Body lean at ${angles.bodyLean} - good balance between power and stability.` });
        } else if (angles.bodyLean <= 40) {
            leanScore = 65;
            feedback.push({ type: 'warn', text: `Body lean at ${angles.bodyLean} - try to stay more upright for better control.` });
        } else {
            leanScore = 40;
            feedback.push({ type: 'bad', text: `Body lean at ${angles.bodyLean} - excessive lean, may lose balance and accuracy.` });
        }
        total += leanScore * 0.15;

        // Plant foot (ideal knee angle 120-160)
        let plantScore;
        if (angles.plantKneeAngle >= 120 && angles.plantKneeAngle <= 160) {
            plantScore = 90;
            feedback.push({ type: 'good', text: `Plant leg stable with knee at ${angles.plantKneeAngle} - solid base for the kick.` });
        } else if (angles.plantKneeAngle >= 100 && angles.plantKneeAngle <= 175) {
            plantScore = 70;
            feedback.push({ type: 'warn', text: `Plant knee at ${angles.plantKneeAngle} - consider adjusting foot placement.` });
        } else {
            plantScore = 45;
            feedback.push({ type: 'bad', text: `Plant knee at ${angles.plantKneeAngle} - poor plant foot position affects kick quality.` });
        }
        total += plantScore * 0.1;

        return {
            total: Math.round(total),
            feedback,
        };
    }

    function resizeCanvas() {
        overlay.width = video.videoWidth;
        overlay.height = video.videoHeight;
    }

    function drawLandmarks(landmarks, kickingLeg) {
        ctx.clearRect(0, 0, overlay.width, overlay.height);

        const connections = [
            [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
            [11, 23], [12, 24], [23, 24],
            [23, 25], [25, 27], [27, 29], [27, 31],
            [24, 26], [26, 28], [28, 30], [28, 32],
        ];

        ctx.strokeStyle = 'rgba(34, 211, 238, 0.4)';
        ctx.lineWidth = 2;
        connections.forEach(([i, j]) => {
            const a = landmarks[i];
            const b = landmarks[j];
            ctx.beginPath();
            ctx.moveTo(a.x * overlay.width, a.y * overlay.height);
            ctx.lineTo(b.x * overlay.width, b.y * overlay.height);
            ctx.stroke();
        });

        const isLeft = kickingLeg === 'left';
        const kickingIndices = isLeft
            ? [LANDMARKS.LEFT_HIP, LANDMARKS.LEFT_KNEE, LANDMARKS.LEFT_ANKLE, LANDMARKS.LEFT_HEEL, LANDMARKS.LEFT_FOOT_INDEX]
            : [LANDMARKS.RIGHT_HIP, LANDMARKS.RIGHT_KNEE, LANDMARKS.RIGHT_ANKLE, LANDMARKS.RIGHT_HEEL, LANDMARKS.RIGHT_FOOT_INDEX];
        const plantIndices = isLeft
            ? [LANDMARKS.RIGHT_HIP, LANDMARKS.RIGHT_KNEE, LANDMARKS.RIGHT_ANKLE]
            : [LANDMARKS.LEFT_HIP, LANDMARKS.LEFT_KNEE, LANDMARKS.LEFT_ANKLE];

        plantIndices.forEach(idx => {
            const lm = landmarks[idx];
            ctx.fillStyle = 'rgba(251, 191, 36, 0.7)';
            ctx.beginPath();
            ctx.arc(lm.x * overlay.width, lm.y * overlay.height, 5, 0, 2 * Math.PI);
            ctx.fill();
        });

        kickingIndices.forEach(idx => {
            const lm = landmarks[idx];
            ctx.fillStyle = 'rgba(34, 211, 238, 1)';
            ctx.beginPath();
            ctx.arc(lm.x * overlay.width, lm.y * overlay.height, 6, 0, 2 * Math.PI);
            ctx.fill();
            ctx.strokeStyle = 'rgba(34, 211, 238, 0.6)';
            ctx.lineWidth = 1;
            ctx.stroke();
        });

        ctx.fillStyle = '#fff';
        ctx.font = `bold ${Math.max(14, overlay.width * 0.02)}px sans-serif`;
        ctx.textAlign = 'center';
        const knee = landmarks[isLeft ? LANDMARKS.LEFT_KNEE : LANDMARKS.RIGHT_KNEE];
        ctx.fillText('KICKING', knee.x * overlay.width, knee.y * overlay.height - 14);

        const plantAnkle = landmarks[isLeft ? LANDMARKS.RIGHT_ANKLE : LANDMARKS.LEFT_ANKLE];
        ctx.fillStyle = '#fbbf24';
        ctx.fillText('PLANT', plantAnkle.x * overlay.width, plantAnkle.y * overlay.height - 14);
    }

    function updateResults(angles, scoreData) {
        document.getElementById('totalScore').textContent = scoreData.total;
        document.getElementById('kneeAngle').textContent = `${angles.kneeAngle}°`;
        document.getElementById('hipAngle').textContent = `${angles.hipAngle}°`;
        document.getElementById('ankleAngle').textContent = `${angles.ankleAngle}°`;
        document.getElementById('bodyLean').textContent = `${angles.bodyLean}°`;
        document.getElementById('plantFoot').textContent = `${angles.plantKneeAngle}°`;
        document.getElementById('balance').textContent = `${angles.balance}x`;

        const scoreCircle = document.getElementById('scoreCircle');
        let color;
        if (scoreData.total >= 80) color = 'var(--green)';
        else if (scoreData.total >= 60) color = 'var(--yellow)';
        else color = 'var(--red)';

        scoreCircle.querySelector('.score-value').style.color = color;

        feedbackList.innerHTML = '';
        scoreData.feedback.forEach(f => {
            const li = document.createElement('li');
            li.className = f.type;
            li.textContent = f.text;
            feedbackList.appendChild(li);
        });
    }

    async function analyzeVideo() {
        if (!video.src || isAnalyzing) return;
        isAnalyzing = true;
        framesData = [];
        currentFrameIdx = 0;

        analyzeBtn.disabled = true;
        progressBar.style.display = 'block';
        resultsSection.style.display = 'none';

        initPose();

        const canvas = document.createElement('canvas');
        const tempCtx = canvas.getContext('2d');
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;

        const totalDuration = video.duration;
        const sampleInterval = 0.1;
        const totalSamples = Math.floor(totalDuration / sampleInterval);

        let sampleIdx = 0;

        await new Promise((resolve) => {
            pose.onResults((results) => {
                if (results.poseLandmarks) {
                    const kickingLeg = detectKickingLeg(results.poseLandmarks);
                    const angles = calculateAngles(results.poseLandmarks, kickingLeg);
                    const scoreData = scoreTechnique(angles);
                    framesData.push({
                        landmarks: results.poseLandmarks,
                        kickingLeg,
                        angles,
                        score: scoreData,
                        time: video.currentTime,
                    });
                } else {
                    framesData.push({ landmarks: null, time: video.currentTime });
                }

                sampleIdx++;
                const pct = Math.min(100, (sampleIdx / totalSamples) * 100);
                progressFill.style.width = `${pct}%`;
                progressText.textContent = `Analyzing... ${Math.round(pct)}%`;

                if (video.currentTime < totalDuration - 0.05) {
                    video.currentTime = Math.min(video.currentTime + sampleInterval, totalDuration);
                } else {
                    resolve();
                }
            });

            video.currentTime = 0;
        });

        await waitForSeek(video, 0);

        for (let i = 0; i < framesData.length; i++) {
            if (framesData[i].landmarks) {
                video.currentTime = framesData[i].time;
                await waitForSeek(video, framesData[i].time);
                resizeCanvas();
                drawLandmarks(framesData[i].landmarks, framesData[i].kickingLeg);

                progressFill.style.width = '100%';
                progressText.textContent = 'Analysis complete!';

                const bestFrame = findBestKickFrame();
                if (bestFrame !== null) {
                    currentFrameIdx = bestFrame;
                    showFrame(currentFrameIdx);
                }

                resultsSection.style.display = 'block';
                break;
            }
        }

        if (framesData.every(f => !f.landmarks)) {
            progressText.textContent = 'No poses detected. Try a clearer video.';
        }

        progressBar.style.display = 'none';
        analyzeBtn.disabled = false;
        resetBtn.style.display = 'inline-flex';
        isAnalyzing = false;
    }

    function findBestKickFrame() {
        let bestIdx = 0;
        let bestScore = -1;
        framesData.forEach((f, i) => {
            if (f.score && f.score.total > bestScore) {
                bestScore = f.score.total;
                bestIdx = i;
            }
        });
        return bestScore >= 0 ? bestIdx : null;
    }

    function showFrame(idx) {
        if (idx < 0 || idx >= framesData.length) return;
        const frame = framesData[idx];
        if (!frame.landmarks) return;

        video.currentTime = frame.time;
        resizeCanvas();
        drawLandmarks(frame.landmarks, frame.kickingLeg);
        updateResults(frame.angles, frame.score);
        frameInfo.textContent = `Frame ${idx + 1} / ${framesData.length}`;
    }

    function waitForSeek(v, time) {
        return new Promise((resolve) => {
            const onSeeked = () => {
                v.removeEventListener('seeked', onSeeked);
                resolve();
            };
            v.addEventListener('seeked', onSeeked);
            if (Math.abs(v.currentTime - time) < 0.01) resolve();
        });
    }

    function resetAll() {
        video.src = '';
        video.classList.remove('active');
        placeholder.classList.remove('hidden');
        videoWrapper.classList.remove('has-video');
        ctx.clearRect(0, 0, overlay.width, overlay.height);
        resultsSection.style.display = 'none';
        progressBar.style.display = 'none';
        resetBtn.style.display = 'none';
        analyzeBtn.disabled = true;
        framesData = [];
        currentFrameIdx = 0;
        fileInput.value = '';
    }

    uploadBtn.addEventListener('click', () => fileInput.click());
    videoWrapper.addEventListener('click', (e) => {
        if (!video.src || video.src === window.location.href) fileInput.click();
    });

    fileInput.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (!file) return;
        const url = URL.createObjectURL(file);
        video.src = url;
        video.load();
        video.addEventListener('loadeddata', () => {
            video.classList.add('active');
            placeholder.classList.add('hidden');
            videoWrapper.classList.add('has-video');
            analyzeBtn.disabled = false;
            resizeCanvas();
        }, { once: true });
    });

    videoWrapper.addEventListener('dragover', (e) => {
        e.preventDefault();
        videoWrapper.style.borderColor = 'var(--accent)';
    });

    videoWrapper.addEventListener('dragleave', () => {
        videoWrapper.style.borderColor = '';
    });

    videoWrapper.addEventListener('drop', (e) => {
        e.preventDefault();
        videoWrapper.style.borderColor = '';
        const file = e.dataTransfer.files[0];
        if (file && file.type.startsWith('video/')) {
            const url = URL.createObjectURL(file);
            video.src = url;
            video.load();
            video.addEventListener('loadeddata', () => {
                video.classList.add('active');
                placeholder.classList.add('hidden');
                videoWrapper.classList.add('has-video');
                analyzeBtn.disabled = false;
                resizeCanvas();
            }, { once: true });
        }
    });

    analyzeBtn.addEventListener('click', analyzeVideo);
    resetBtn.addEventListener('click', resetAll);

    prevFrameBtn.addEventListener('click', () => {
        if (currentFrameIdx > 0) {
            currentFrameIdx--;
            showFrame(currentFrameIdx);
        }
    });

    nextFrameBtn.addEventListener('click', () => {
        if (currentFrameIdx < framesData.length - 1) {
            currentFrameIdx++;
            showFrame(currentFrameIdx);
        }
    });
})();
