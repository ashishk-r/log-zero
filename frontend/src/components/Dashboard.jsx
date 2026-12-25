import React, { useState, useEffect } from 'react';
import axios from 'axios';

const Dashboard = () => {
    const [status, setStatus] = useState(null);
    const [loading, setLoading] = useState(true);

    useEffect(() => {
        const fetchStatus = async () => {
            try {
                // In a real app, point this to your actual backend URL or use a proxy
                const response = await axios.get('http://localhost:8000/api/v1/status');
                setStatus(response.data);
            } catch (error) {
                console.error("Error fetching status:", error);
                setStatus({ status: 'offline', models_loaded: [] });
            } finally {
                setLoading(false);
            }
        };

        fetchStatus();
    }, []);

    if (loading) return <div>Loading system status...</div>;

    return (
        <div style={{ padding: '20px', border: '1px solid #ccc', borderRadius: '5px' }}>
            <h2>System Status: {status?.status}</h2>
            <h3>Active AI Models:</h3>
            <ul>
                {status?.models_loaded?.map(model => (
                    <li key={model}>{model}</li>
                ))}
            </ul>
        </div>
    );
};

export default Dashboard;
