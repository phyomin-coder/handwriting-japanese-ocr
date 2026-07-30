<?php

use Illuminate\Database\Migrations\Migration;
use Illuminate\Database\Schema\Blueprint;
use Illuminate\Support\Facades\Schema;

return new class extends Migration
{
    /**
     * Run the migrations.
     */
    public function up(): void
    {
        Schema::table('ocr_results', function (Blueprint $table) {
            $table->string('kana')->nullable()->after('text');
            $table->string('gender')->nullable()->after('kana');
            $table->string('birth_date')->nullable()->after('gender');
            $table->string('postal_code')->nullable()->after('birth_date');
            $table->text('address')->nullable()->after('postal_code');
            $table->string('phone_number')->nullable()->after('address');
        });
    }

    /**
     * Reverse the migrations.
     */
    public function down(): void
    {
        Schema::table('ocr_results', function (Blueprint $table) {
            $table->dropColumn([
                'kana',
                'gender',
                'birth_date',
                'postal_code',
                'address',
                'phone_number',
            ]);
        });
    }
};
