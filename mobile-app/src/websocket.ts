
export type GestureEvent = {
    session_id: string;
    event_id: number;
    gesture: string;
    confidence: number;
    text: string;
    language: string;
    timestamp_ms: number;
    data_source: string;
    model_version: string;
    latency_ms: {
        feature_ms: number;
        model_ms: number;
        recognition_lag_ms: number;
    };
    is_mock?: boolean;
};

export function connectToBackend(
    serverIp: string,
    onEvent: (event: GestureEvent) => void,
    onStatus: (status: string) => void
) {
    let socket: WebSocket | null = null;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
    let manuallyClosed = false;

    const connect = () => {
        if (manuallyClosed) return;

        onStatus('Connecting...');

        socket = new WebSocket(`ws://${serverIp}:8000/ws`);

        socket.onopen = () => {
            console.log('SignBridge: WebSocket connected');
            onStatus('Connected');
        };

        socket.onmessage = (message) => {
            try {
                const event: GestureEvent = JSON.parse(message.data);
                onEvent(event);
            } catch {
                onStatus('Invalid message received');
            }
        };

        socket.onerror = () => {
            console.log('SignBridge: WebSocket connection error');
            onStatus('Connection error');
        };

        socket.onclose = (event) => {
            console.log('SignBridge: WebSocket closed', event.code, event.reason);

            if (!manuallyClosed) {
                onStatus('Disconnected - retrying...');
                reconnectTimer = setTimeout(connect, 2000);
            }
        };
    };

    connect();

    return {
        close: () => {
            manuallyClosed = true;

            if (reconnectTimer) {
                clearTimeout(reconnectTimer);
            }

            socket?.close();
        },
    };
}
