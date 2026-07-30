'use client';

import React, { useState } from 'react';

type OCRRecord = {
  id?: number;
  name_kanji?: string | null;
  kana?: string | null;
  gender?: string | null;
  birth_date?: string | null;
  birth_date_iso?: string | null;
  postal_code?: string | null;
  address?: string | null;
  phone_number?: string | null;
  structured_data?: {
    extracted?: Record<string, string | null>;
    lines?: string[];
    raw_text?: string;
  };
};

export default function OcrDashboard() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<string | null>(null);
  const [record, setRecord] = useState<OCRRecord | null>(null);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const selectedFile = e.target.files[0];
      setFile(selectedFile);
      setPreview(URL.createObjectURL(selectedFile));
      setResult(null);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) return;

    setLoading(true);
    const formData = new FormData();
    formData.append('image', file);

    try {
      const apiUrl = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';
      const response = await fetch(`${apiUrl}/api/ocr/process`, {
        method: 'POST',
        headers: {
          Accept: 'application/json',
        },
        body: formData,
      });

      const responseText = await response.text();
      let resData: { success?: boolean; data?: { text?: string }; record?: OCRRecord | null; error?: string } = {};

      try {
        resData = JSON.parse(responseText);
      } catch {
        resData = {
          success: false,
          error: responseText || 'Unexpected response from backend.',
        };
      }

      if (resData.success && resData.data?.text) {
        setResult(resData.data.text);
        setRecord(resData.record ?? null);
      } else {
        setResult(resData.error || 'Error extracting text.');
        setRecord(null);
      }
    } catch (err) {
      console.error(err);
      setResult('Failed to connect to backend service.');
      setRecord(null);
    } finally {
      setLoading(false);
    }
  };

  return (
    <main style={{ maxWidth: '900px', margin: '40px auto', fontFamily: 'sans-serif', padding: '0 20px' }}>
      <h2>Japanese Handwriting OCR Extraction</h2>
      
      <form onSubmit={handleSubmit} style={{ marginBottom: '20px' }}>
        <input type="file" accept="image/*" onChange={handleFileChange} />
        <button type="submit" disabled={!file || loading} style={{ marginLeft: '10px', padding: '8px 16px' }}>
          {loading ? 'Processing Image...' : 'Extract Text'}
        </button>
      </form>

      <div style={{ display: 'flex', gap: '20px', marginTop: '20px' }}>
        {preview && (
          <div style={{ flex: 1 }}>
            <h3>Uploaded Document</h3>
            <img src={preview} alt="Source Document" style={{ maxWidth: '100%', border: '1px solid #ccc' }} />
          </div>
        )}

        {result && (
          <div style={{ flex: 1, backgroundColor: '#f9f9f9', padding: '15px', borderRadius: '8px' }}>
            <h3>Recognized Text Output</h3>
            <pre style={{ whiteSpace: 'pre-wrap', fontSize: '18px', fontWeight: 'bold' }}>{result}</pre>
            {record?.id && (
              <p style={{ marginTop: '12px', color: '#555' }}>Saved record ID: {record.id}</p>
            )}
            {(record?.name_kanji || record?.kana || record?.gender || record?.birth_date || record?.birth_date_iso || record?.postal_code || record?.address || record?.phone_number) && (
              <div style={{ marginTop: '12px' }}>
                <h4>Stored Fields</h4>
                <div style={{ display: 'grid', gap: '6px' }}>
                  <div><strong>name_kanji:</strong> {record.name_kanji || '-'}</div>
                  <div><strong>kana:</strong> {record.kana || '-'}</div>
                  <div><strong>gender:</strong> {record.gender || '-'}</div>
                  <div><strong>birth_date:</strong> {record.birth_date || '-'}</div>
                  <div><strong>birth_date_iso:</strong> {record.birth_date_iso || '-'}</div>
                  <div><strong>postal_code:</strong> {record.postal_code || '-'}</div>
                  <div><strong>address:</strong> {record.address || '-'}</div>
                  <div><strong>phone_number:</strong> {record.phone_number || '-'}</div>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </main>
  );
}
