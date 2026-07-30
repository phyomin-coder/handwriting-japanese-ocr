<?php

namespace App\Models;


use Illuminate\Database\Eloquent\Model;


class OCRResult extends Model
{
    protected $table = 'ocr_results';

    protected $fillable = [
        'image',
        'original_name',
        'mime_type',
        'file_size',
        'status',
        'error_message',
        'text',
        'name_kanji',
        'kana',
        'gender',
        'birth_date',
        'birth_date_iso',
        'postal_code',
        'address',
        'phone_number',
        'structured_data',
        'ai_response',
    ];

    protected $casts = [
        'structured_data' => 'array',
        'ai_response' => 'array',
        'file_size' => 'integer',
    ];

}
